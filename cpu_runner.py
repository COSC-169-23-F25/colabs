# cpu_runner.py
import os, shlex, subprocess, sys
from IPython.core.magic import Magics, cell_magic, magics_class
from IPython.core.magic_arguments import argument, magic_arguments, parse_argstring
from IPython.display import display, HTML

def displayHTML(html_code):
    display(HTML(html_code))

def parse_flaglist(s: str):
    """Accept comma-separated OR shell-quoted flag strings."""
    if not s:
        return []
    if ("," in s) and not any(q in s for q in "\"' "):
        return [tok for tok in s.split(",") if tok]
    return shlex.split(s)

def pkgconfig_flags(pkgs):
    """Return (cflags, ldflags) from pkg-config for comma-separated pkgs."""
    if not pkgs:
        return [], []
    names = [p for p in pkgs.split(",") if p]
    cflags, ldflags = [], []
    try:
        out = subprocess.check_output(["pkg-config", "--cflags"] + names, text=True)
        cflags += shlex.split(out.strip())
    except Exception:
        pass
    try:
        out = subprocess.check_output(["pkg-config", "--libs"] + names, text=True)
        ldflags += shlex.split(out.strip())
    except Exception:
        pass
    return cflags, ldflags

def stream_proc(cmd, *, shell=False, timeout=None, env=None, stdin_data=None):
    """
    Run a process and stream combined stdout/stderr line-by-line.
    If stdin_data is provided, fall back to run()+print (no incremental streaming).
    """
    if stdin_data is not None:
        res = subprocess.run(
            cmd, shell=shell, input=stdin_data, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=timeout
        )
        print(res.stdout, end="" if res.stdout.endswith("\n") else "\n")
        return res.returncode, res.stdout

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

def choose_compiler(src_name, explicit_cc=None):
    if explicit_cc:
        return explicit_cc
    return "gcc" if src_name.endswith(".c") else "g++"

@magics_class
class CPP(Magics):
    @staticmethod
    def build(cmd, timeout=None):
        print("[build]     ", " ".join(cmd))
        rc, _ = stream_proc(cmd, timeout=timeout)
        return rc

    @staticmethod
    def run(executable, args=None, timeout=None, stdin_data=None):
        if args is None: args = []
        run_cmd = ["./" + executable] + args
        print("[run]       ", " ".join(run_cmd))
        rc, _ = stream_proc(run_cmd, timeout=timeout, stdin_data=stdin_data)
        if rc != 0:
            print(f"Execution failed (exit code {rc}).")
        return rc

    @magic_arguments()
    @argument('-n', '--name', type=str, help='Source filename (.cpp or .c). Default: src.cpp')
    @argument('--cc', type=str, help='Compiler (g++, clang++, gcc, clang). Auto by extension if omitted.')
    @argument('--std', type=str, help='Language standard (e.g., c11, c17, c++17, c++20).')
    @argument('--cflags', type=str, help='Extra compiler flags (CSV or shell-quoted).')
    @argument('--ldflags', type=str, help='Extra linker flags (CSV or shell-quoted).')
    @argument('--pkg', type=str, help='Comma-separated pkg-config packages (e.g., opencv4,eigen3).')
    @argument('--openmp', action='store_true', help='Enable OpenMP (-fopenmp).')
    @argument('--sanitize', type=str, help='Comma list of sanitizers (e.g., address,undefined).')
    @argument('--color', action='store_true', help='Force colored diagnostics.')
    @argument('--args', type=str, help='Program args (shell-quoted).')
    @argument('--stdin', type=str, help='String to pass to program stdin.')
    @argument('--timeout', type=int, help='Timeout (seconds) for build/run.')
    @argument('--norun', action='store_true', help='Compile only; do not run.')
    @argument('--style', type=str, help='Pygments style for syntax highlight.')
    @cell_magic
    def cpurun(self, line='', cell=None):
        """C/C++ cell magic with streamed output, pkg-config, sanitizers, OpenMP, args, and stdin."""
        # Lazy import for highlight
        from pygments import highlight
        from pygments.lexers import CppLexer
        from pygments.formatters import HtmlFormatter

        args = parse_argstring(self.cpurun, line)

        # Filename & compiler
        name = args.name if args.name else 'src.cpp'
        if not name.endswith(('.cpp', '.c')):
            raise Exception('Name must end with .cpp or .c')
        cc = choose_compiler(name, args.cc)

        # Write source
        with open(name, 'w') as f:
            f.write(cell)

        exe = name.rsplit('.', 1)[0]
        timeout = args.timeout if args.timeout else None

        # Standards and flags
        cflags = []
        ldflags = []
        if args.std:
            stdflag = f"-std={args.std}"
            cflags.append(stdflag)
        else:
            # Sensible defaults
            cflags.append("-std=c11" if name.endswith(".c") else "-std=c++17")

        if args.openmp:
            cflags.append("-fopenmp"); ldflags.append("-fopenmp")

        if args.color:
            cflags.append("-fdiagnostics-color=always")

        if args.sanitize:
            san = args.sanitize.replace(" ", "")
            cflags += [f"-fsanitize={san}"]
            ldflags += [f"-fsanitize={san}"]

        # pkg-config
        pc_c, pc_l = pkgconfig_flags(args.pkg) if args.pkg else ([], [])
        cflags += pc_c
        ldflags += pc_l

        # user flags
        cflags += parse_flaglist(args.cflags)
        ldflags += parse_flaglist(args.ldflags)

        # Build command (single-step is simplest)
        build_cmd = [cc] + cflags + [name, "-o", exe] + ldflags
        rc = self.build(build_cmd, timeout=timeout)
        if rc != 0 or args.norun:
            if args.style:
                displayHTML(highlight(cell, CppLexer(), HtmlFormatter(full=True, nobackground=True, style=args.style)))
            return

        try:
            os.chmod(exe, 0o755)
        except Exception:
            pass

        run_args = shlex.split(args.args) if args.args else []
        self.run(exe, args=run_args, timeout=timeout, stdin_data=args.stdin)

        if args.style:
            displayHTML(highlight(cell, CppLexer(), HtmlFormatter(full=True, nobackground=True, style=args.style)))

def load_ipython_extension(ip):
    os.system('pip install -q pygments ipywidgets')
    ip.register_magics(CPP(ip))