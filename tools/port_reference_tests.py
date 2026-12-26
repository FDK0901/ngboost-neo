"""Derives tests/python from the reference's tests: the import name changes, nothing else.
usage: port_tests.py <upstream clone> <revision> <output directory>"""
import pathlib, re, subprocess, sys
repo, rev, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
names = subprocess.run(["git", "-C", repo, "ls-tree", "--name-only", rev, "tests/"], capture_output=True, text=True, check=True).stdout.split()
for name in names:
    text = subprocess.run(["git", "-C", repo, "show", f"{rev}:{name}"], capture_output=True, text=True, check=True).stdout
    text = re.sub(r"^(\s*)from ngboost(?=[\s.])", r"\1from ngboost_neo", text, flags=re.M)
    text = re.sub(r"^import ngboost\n\n\n", "import ngboost_neo as ngboost\n", text, flags=re.M)
    text = re.sub(r"^(\s*)import ngboost$", r"\1import ngboost_neo as ngboost", text, flags=re.M)
    text = re.sub(r'"ngboost\.(?=[a-z_]+\.[A-Za-z_])', '"ngboost_neo.', text)  # type names in strings
    (out / pathlib.Path(name).name).write_text(text)
print(len(names), "files")
