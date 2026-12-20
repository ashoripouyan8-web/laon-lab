"""ساخت فایل نهایی تک‌فایل: dist/LoanLab_Pro.html (بدون نیاز به نصب و سرور).

اجرا:  python train.py  &&  python build.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
WEB = ROOT / "web"


def build():
    model = (ROOT / "build/model.json").read_text(encoding="utf-8")
    json.loads(model)  # فقط اطمینان از معتبر بودن
    data = model.replace("</", "<\\/")
    parts = ["engine.js", "format.js", "charts.js", "views.js", "lessons.js", "app.js"]
    script = '"use strict";\nconst DATA = ' + data + ";\n" + "\n".join((WEB / p).read_text(encoding="utf-8") for p in parts)
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for marker, text in (("<!--STYLE-->", "<style>\n" + (WEB / "style.css").read_text(encoding="utf-8") + "</style>"),
                         ("<!--LEARN-->", (WEB / "learn.html").read_text(encoding="utf-8")),
                         ("<!--SCRIPT-->", "<script>\n" + script.replace("</script", "<\\/script") + "\n</script>")):
        assert html.count(marker) == 1, marker
        html = html.replace(marker, text)
    out = ROOT / "dist/LoanLab_Pro.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"dist/LoanLab_Pro.html  {len(html.encode()) // 1024} KB")


if __name__ == "__main__":
    build()
