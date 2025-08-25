# gpu_runner.py
import os, shlex, subprocess
from IPython.core.magic import Magics, cell_magic, magics_class
from IPython.core.magic_arguments import argument, magic_arguments, parse_argstring
from IPython.display import display, HTML

def displayHTML(html_code):
    display(HTML(html_code))

def stream_proc(cmd, shell=False, timeout=None, env=None):
    """Run a process and stream combined stdout/stderr line-by-line."""
    proc = subprocess.Popen(
        cmd, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, universal_newlines=True, env=env
    )
    out_lines = []
    try:
        for line in proc.stdout:
            print(line.rstrip())
            out_lines.append(line)
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        print(f"[runner] Process timed out after {timeout} seconds.")
        rc = 124
    return rc, "".join(out_lines)

def parse_flaglist(s: str):
    """Accept comma-separated OR shell-quoted flag strings."""
    if not s:
        return []
    if ("," in s) and not any(q in s for q in "\"' "):
        return [tok for tok in s.split(",") if tok]
    return shlex.split(s)

def detect_sm_arch():
    # Try direct compute capability
    try:
        rc, out = stream_proc(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
        if rc == 0 and out.strip():
            cap = out.strip().splitlines()[0].strip()  # e.g., "8.0"
            major, minor = cap.split(".")
            return f"sm_{major}{minor}"
    except Exception:
        pass
    # Fallback: map from product name
    try:
        rc, out = stream_proc(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
        if rc == 0 and out.strip():
            name = out.strip().splitlines()[0]
            name_u = name.upper()
            if "T4" in name_u: return "sm_75"
            if "V100" in name_u: return "sm_70"
            if "P100" in name_u: return "sm_60"
            if "A100" in name_u: return "sm_80"
            if "L4" in name_u: return "sm_89"
            if "H100" in name_u: return "sm_90"   # nvcc may also accept sm_90a depending on version
    except Exception:
        pass
    return "sm_70"  # safe default on many Colab GPUs

@magics_class
class GPURun(Magics):
    @staticmethod
    def build_env():
        env = os.environ.copy()
        # Be forgiving if PATH/LD_LIBRARY_PATH aren’t set yet
        cuda_bins = ["/usr/local/cuda/bin", "/usr/local/cuda-12.4/bin"]
        for p in cuda_bins:
            if os.path.isdir(p) and p not in env.get("PATH",""):
                env["PATH"] = p + ":" + env.get("PATH","")
        cuda_libs = ["/usr/local/cuda/lib64", "/usr/local/cuda-12.4/lib64"]
        for p in cuda_libs:
            if os.path.isdir(p):
                env["LD_LIBRARY_PATH"] = p + ":" + env.get("LD_LIBRARY_PATH","")
        return env

    @staticmethod
    def compile(src, out, arch, cflags=None, ldflags=None, objects=None, emit_ptx=False, timeout=None):
        compiler = "nvcc"
        if cflags is None: cflags = []
        if ldflags is None: ldflags = []
        if objects is None: objects = []

        arch_flag = [f"-arch={arch}"] if arch else []
        # Single-step nvcc link (nvcc handles host+device objects fine)
        cmd = [compiler] + arch_flag + cflags + ["-o", out, src] + objects + ldflags
        print("[nvcc build] ", " ".join(cmd))
        rc, _ = stream_proc(cmd, env=GPURun.build_env(), timeout=timeout)
        if rc != 0:
            print("Build failed.")
            return rc

        try:
            os.chmod(out, 0o755)
        except Exception:
            pass

        if emit_ptx:
            ptx_out = os.path.splitext(out)[0] + ".ptx"
            ptx_cmd = [compiler] + arch_flag + cflags + ["-ptx", src, "-o", ptx_out]
            print("[nvcc ptx]   ", " ".join(ptx_cmd))
            rc_ptx, _ = stream_proc(ptx_cmd, env=GPURun.build_env(), timeout=timeout)
            if rc_ptx != 0:
                print("PTX emission failed.")

        return 0

    @staticmethod
    def run(out, run_args=None, timeout=None, sanitize=False):
        if run_args is None: run_args = []
        exe_cmd = ["./" + out] + run_args
        if sanitize:
            # Only if compute-sanitizer is available
            rc, _ = stream_proc(["which","compute-sanitizer"])
            if rc == 0:
                exe_cmd = ["compute-sanitizer"] + exe_cmd
            else:
                print("[warn] compute-sanitizer not found; running without it.")
        print("[run]        ", " ".join(exe_cmd))
        rc, _ = stream_proc(exe_cmd, env=GPURun.build_env(), timeout=timeout)
        if rc != 0:
            print(f"Execution failed (exit code {rc}).")
        return rc

    @magic_arguments()
    @argument('-n','--name', type=str, help='Filename to write (.cu or .h). Default: src.cu')
    @argument('-o','--objects', type=str, help='Comma-separated extra .o/.a files to link.')
    @argument('--cflags', type=str, help='Extra NVCC compile flags (CSV or shell-quoted).')
    @argument('--ldflags', type=str, help='Extra linker flags (CSV or shell-quoted).')
    @argument('--args', type=str, help='Program args (shell-quoted).')
    @argument('--timeout', type=int, help='Timeout (s) for build/run.')
    @argument('--arch', type=str, help='sm_XX | auto (default: auto)')
    @argument('--ptx', action='store_true', help='Also emit a .ptx file.')
    @argument('--sanitize', action='store_true', help='Run under compute-sanitizer if available.')
    @argument('--norun', action='store_true', help='Build only; do not run.')
    @argument('--style', type=str, help='Pygments style for syntax highlight.')
    @cell_magic
    def gpurun(self, line='', cell=None):
        """CUDA cell magic: compile & run with streamed output, auto arch, flags, args, timeout."""
        from pygments import highlight
        from pygments.lexers import CppLexer
        from pygments.formatters import HtmlFormatter

        args = parse_argstring(self.gpurun, line)

        # Choose filename
        name = args.name if args.name else 'src.cu'
        if not name.endswith(('.cu', '.h')):
            raise Exception('Name must end with .cu or .h')

        # Write source
        with open(name, 'w') as f:
            f.write(cell)

        out = name.rsplit('.', 1)[0]
        extra_objs = args.objects.split(',') if args.objects else []
        cflags = parse_flaglist(args.cflags) if args.cflags else []
        ldflags = parse_flaglist(args.ldflags) if args.ldflags else []
        run_args = shlex.split(args.args) if args.args else []
        timeout = args.timeout if args.timeout else None

        # Arch selection
        arch = (args.arch or "auto").strip()
        if arch == "auto":
            arch = detect_sm_arch()

        rc = GPURun.compile(
            src=name, out=out, arch=arch,
            cflags=cflags, ldflags=ldflags, objects=extra_objs,
            emit_ptx=bool(args.ptx), timeout=timeout
        )
        if rc != 0 or args.norun:
            if args.style:
                displayHTML(highlight(cell, CppLexer(), HtmlFormatter(full=True, nobackground=True, style=args.style)))
            return

        GPURun.run(out, run_args=run_args, timeout=timeout, sanitize=bool(args.sanitize))

        if args.style:
            displayHTML(highlight(cell, CppLexer(), HtmlFormatter(full=True, nobackground=True, style=args.style)))

def load_ipython_extension(ip):
    os.system('pip install -q pygments ipywidgets')
    ip.register_magics(GPURun(ip))