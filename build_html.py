import markdown, os
H=os.path.dirname(os.path.abspath(__file__))+"/"
body=markdown.markdown(open(H+"blog.md").read(), extensions=["fenced_code","sane_lists"])
css="""body{margin:0;background:#fbfaf7;color:#1c1c1c;font:18px/1.65 Georgia,'Times New Roman',serif}
main{max-width:820px;margin:0 auto;padding:48px 24px 96px}
h1{font:800 38px/1.15 -apple-system,Helvetica,Arial,sans-serif;margin:0 0 24px}
h2{font:700 27px/1.25 -apple-system,Helvetica,Arial,sans-serif;margin:52px 0 12px;padding-top:8px;border-top:3px solid #d9480f}
h3{font:700 21px -apple-system,Helvetica,Arial,sans-serif;margin:30px 0 8px}
img{max-width:100%;border:1px solid #dcd8cf;border-radius:8px;margin:14px 0;background:#fbfaf7}
pre{background:#161b22;color:#e6edf3;padding:16px 18px;border-radius:8px;overflow-x:auto;font:14px/1.5 Menlo,monospace}
code{font:15px Menlo,monospace;background:#efece4;padding:1px 5px;border-radius:4px}pre code{background:none;padding:0}
li{margin:6px 0}a{color:#c2255c;word-break:break-all}"""
open(H+"blog.html","w").write(f"<!doctype html><html><head><meta charset='utf-8'><title>GPU Kernels 101</title><style>{css}</style></head><body><main>{body}</main></body></html>")
print("html ok")
