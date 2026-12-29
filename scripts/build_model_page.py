# ruff: noqa: E501  (long lines are page text)
"""Regenerate the "CRF and ParsBERT" page inside web/index.html.

Formulas are written in LaTeX and converted once to MathML, so the page needs no
math library in the browser. Run after editing:  python scripts/build_model_page.py
(needs: pip install latex2mathml)
"""

from __future__ import annotations

import re
from pathlib import Path

from latex2mathml.converter import convert

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
START, END = "<!-- models-page:start -->", "<!-- models-page:end -->"


def math(tex: str) -> str:
    return f'<div class="mp-eq" dir="ltr">{convert(tex, display="block")}</div>'


def m(tex: str) -> str:
    return f'<bdi dir="ltr">{convert(tex)}</bdi>'


def table(head: list[str], rows: list[list[str]]) -> str:
    cells = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


def flow(*steps: tuple[str, str]) -> str:
    return '<ol class="arch">' + "".join(f"<li><b>{a}</b><span>{b}</span></li>" for a, b in steps) + "</ol>"


def card(anchor: str, title: str, body: str) -> str:
    return f'<article class="box mp" id="mp-{anchor}"><h2>{title}</h2>{body}</article>'


def chain_svg() -> str:
    words = ["x₁ = او", "x₂ = کتاب", "x₃ = را", "x₄ = خرید"]
    out = ['<svg class="chain" viewBox="0 0 520 190" role="img" aria-label="گراف CRF زنجیره‌ای" direction="ltr">']
    for i, word in enumerate(words):
        x = 70 + i * 126
        if i < 3:
            out.append(f'<path d="M{x + 24},50H{x + 102}"/><rect class="factor" x="{x + 56}" y="43" width="14" height="14"/>')
            out.append(f'<text class="small" x="{x + 63}" y="33">T</text>')
        out.append(f'<path d="M{x},74V134"/><rect class="factor emit" x="{x - 7}" y="97" width="14" height="14"/>')
        out.append(f'<text class="small" x="{x + 18}" y="109">E</text>')
        out.append(f'<circle cx="{x}" cy="50" r="24"/><text x="{x}" y="55">y{"₁₂₃₄"[i]}</text>')
        out.append(f'<rect class="word" x="{x - 50}" y="134" width="100" height="34" rx="10"/><text x="{x}" y="156">{word}</text>')
    return "".join(out) + "</svg>"


def crf_page() -> str:
    parts = []
    parts.append(card("crf", "CRF: ایده در سه جمله", """
<p><bdi>Conditional Random Field</bdi> زنجیره‌ای به <b>کل دنباله‌ی برچسب</b> یک امتیاز می‌دهد. امتیاز از دو چیز ساخته می‌شود: سرنخ‌های هر واژه (emission) و سازگاری برچسب‌های کنار هم (transition). سپس دنباله‌ای را انتخاب می‌کند که امتیازش از همه بیشتر است.</p>
<p>CRF <b>تفکیکی</b> است: مستقیم احتمال برچسب‌ها به شرط جمله را مدل می‌کند و لازم نیست بگوید واژه‌ها چطور تولید شده‌اند. پس می‌تواند از سرنخ‌های هم‌پوشان، مثل پسوند و واژه‌ی بعدی، با هم استفاده کند.</p>""" + chain_svg() + """
<p class="muted">دایره‌ها برچسب‌های پنهان‌اند. مربع‌ها «عامل» هستند: T دو برچسب مجاور را و E برچسب را با ویژگی‌های واژه می‌سنجد.</p>"""))

    parts.append(card("crf-arch", "CRF: معماری در این پروژه", flow(
        ("جمله", "توکن‌ها، با حفظ نیم‌فاصله"),
        ("ویژگی‌ها", "برای هر واژه، حدود ۱۵ سرنخ"),
        ("وزن‌ها θ", "امتیاز هر برچسب = جمع وزن سرنخ‌ها"),
        ("گذارها T", "ماتریس ۱۶×۱۶"),
        ("Viterbi", "بهترین دنباله"),
        ("برچسب‌ها", "یک برچسب برای هر واژه")) + "<h3>ویژگی‌های هر واژه</h3>" + table(
        ["گروه", "نام در کد", "چه کمکی می‌کند"],
        [["خود واژه", "<bdi>word.lower, word.length, word.isdigit</bdi>", "واژه‌های پرتکرار و عددها"],
         ["پیشوند و پسوند", "<bdi>prefix.1–3, suffix.1–3</bdi>", "«می‌» نشانه‌ی فعل و «ها» نشانه‌ی اسم است"],
         ["همسایه‌ها", "<bdi>-1:word, +1:word</bdi>", "پیش از «را» معمولاً مفعول می‌آید"],
         ["جای واژه", "<bdi>position.start, position.end, BOS, EOS</bdi>", "فعل فارسی معمولاً آخر جمله است"],
         ["سوگیری", "<bdi>bias</bdi>", "فراوانی کلی هر برچسب"]])))

    parts.append(card("crf-math", "CRF: فرمول‌ها", "<h3>۱. امتیاز یک دنباله‌ی برچسب</h3>" + math(
        r"s(x,y)=\sum_{t=1}^{n} E_t(y_t)+\sum_{t=2}^{n} T(y_{t-1},y_t),\qquad E_t(y)=\sum_{k}\theta_{k,y}\,f_k(x,t)")
        + f"<p>{m('f_k')} سرنخ شماره‌ی k است (مثلاً «پسوندِ ید») و {m(chr(92) + 'theta_{k,y}')} وزنی که مدل برای برچسب y یاد گرفته.</p>"
        + "<h3>۲. تبدیل امتیاز به احتمال</h3>" + math(r"P(y\mid x)=\frac{\exp\, s(x,y)}{Z(x)},\qquad Z(x)=\sum_{y'}\exp\, s(x,y')")
        + f"<p>{m('Z(x)')} جمع روی <b>همه‌ی</b> دنباله‌هاست: با ۱۶ برچسب و ۱۰ واژه، {m('16^{10}')} دنباله. آن را با الگوریتم پیشرو و بدون شمردن تک‌تک دنباله‌ها حساب می‌کنند.</p>"
        + "<h3>۳. پیشرو، پسرو و احتمال هر واژه</h3>"
        + math(r"\alpha_t(j)=\sum_{i}\alpha_{t-1}(i)\,\exp\big(T(i,j)+E_t(j)\big),\qquad Z(x)=\sum_j \alpha_n(j)")
        + math(r"\beta_t(i)=\sum_{j}\exp\big(T(i,j)+E_{t+1}(j)\big)\,\beta_{t+1}(j),\qquad \beta_n(i)=1")
        + math(r"P(y_t=j\mid x)=\frac{\alpha_t(j)\,\beta_t(j)}{Z(x)}")
        + "<h3>۴. رمزگشایی با Viterbi</h3>"
        + math(r"\delta_t(j)=\max_i\big[\delta_{t-1}(i)+T(i,j)\big]+E_t(j),\qquad \delta_1(j)=E_1(j)")
        + math(r"\psi_t(j)=\mathrm{argmax}_i\big[\delta_{t-1}(i)+T(i,j)\big]")
        + f"<p>در پایان از {m(chr(92) + 'mathrm{argmax}_j ' + chr(92) + 'delta_n(j)')} شروع می‌کنیم و با {m(chr(92) + 'psi')} به عقب برمی‌گردیم. هزینه {m('O(nL^2)')} است.</p>"))

    parts.append(card("crf-live", "CRF: یک مثال با عددهای واقعی", """
<p>جمله‌ای را که آخرین بار تحلیل کرده‌اید (اگر با CRF بوده) یا یک جمله‌ی ضبط‌شده را می‌بینید. روی هر واژه بزنید تا حسابش باز شود. همه‌ی عددها خروجی خود مدل‌اند.</p>
<div id="mp-crf-demo"></div>"""))

    parts.append(card("crf-train", "CRF: آموزش", "<p>وزن‌ها طوری انتخاب می‌شوند که دنباله‌ی درستِ جمله‌های train محتمل شود. دو جریمه جلوی بزرگ‌شدن وزن‌ها را می‌گیرند:</p>"
        + math(r"\mathcal{J}(\theta)=-\sum_{m=1}^{M}\log P_\theta\big(y^{(m)}\mid x^{(m)}\big)+c_1\lVert\theta\rVert_1+c_2\lVert\theta\rVert_2^2")
        + "<p>گرادیان معنای ساده‌ای دارد: تعدادی که مدل <b>انتظار دارد</b> یک سرنخ را ببیند منهای تعدادی که در داده <b>دیده شده</b>.</p>"
        + math(r"\frac{\partial\,(-\log P)}{\partial\theta_k}=\mathbb{E}_{y\sim P_\theta}\big[F_k(x,y)\big]-F_k\big(x,y^{\text{gold}}\big),\qquad F_k(x,y)=\sum_t f_k(x,t,y_t)")
        + table(["تنظیم", "مقدار"], [["بهینه‌ساز", "<bdi>L-BFGS</bdi>"], ["<bdi>c1, c2</bdi>", "۰٫۱ و ۰٫۱"], ["تعداد تکرار", "۵۰"],
                                      ["داده‌ی آموزش", "۲۶٬۱۹۶ جمله، ۴۵۲٬۴۹۶ واژه"], ["زمان آموزش ثبت‌شده", "حدود ۱۴۱ ثانیه روی CPU"],
                                      ["برچسب‌ها", "۱۶ برچسب UPOS"]])))
    return "".join(parts)


def bert_page() -> str:
    parts = []
    parts.append(card("bert", "ParsBERT: ایده در سه جمله", """
<p><bdi>ParsBERT</bdi> یک شبکه‌ی <bdi>Transformer</bdi> از خانواده‌ی BERT است که پیش‌تر روی حجم زیادی متن فارسی آموزش دیده است. برای هر واژه برداری می‌سازد که به <b>کل جمله</b> وابسته است. ما روی آن یک لایه‌ی دسته‌بندی ۱۶تایی گذاشتیم و کل شبکه را روی PerDT تنظیم دقیق (fine-tune) کردیم.</p>
<p>فرق اصلی با CRF: سرنخ‌ها را کسی دستی تعریف نمی‌کند؛ شبکه خودش آن‌ها را یاد می‌گیرد. مدل پایه <bdi>HooshvareLab/bert-fa-base-uncased</bdi> است.</p>"""))

    parts.append(card("bert-arch", "ParsBERT: معماری", flow(
        ("واژه‌ها", "همان توکن‌های پروژه"),
        ("WordPiece", "زیرواژه‌ها و [CLS]، [SEP]"),
        ("Embedding", "واژه + جایگاه + بخش، ۷۶۸ بعد"),
        ("۱۲ لایه‌ی Encoder", "توجه و شبکه‌ی پیش‌خور"),
        ("لایه‌ی خطی", "۷۶۸ ← ۱۶"),
        ("Softmax", "برچسب از زیرواژه‌ی اول"))
        + """<h3>داخل یک لایه‌ی Encoder</h3>
<div class="layer" dir="ltr"><div>H (ورودی لایه)</div><i></i><div class="core">Multi-Head Self-Attention · 12 heads × 64</div><i></i><div>Add &amp; LayerNorm</div><i></i><div class="core">Feed-Forward · 768 → 3072 → 768, GELU</div><i></i><div>Add &amp; LayerNorm</div><i></i><div>H′ (خروجی لایه)</div></div>"""
        + table(["مشخصه", "مقدار"], [["لایه", "۱۲"], ["اندازه‌ی بردار", "۷۶۸"], ["سرهای توجه", "۱۲"], ["لایه‌ی میانی", "۳۰۷۲"],
                                     ["اندازه‌ی واژگان", "حدود ۱۰۰ هزار زیرواژه"], ["تعداد پارامتر", "حدود ۱۶۲ میلیون"], ["بیشینه‌ی طول", "۲۵۶ زیرواژه"]])))

    parts.append(card("bert-math", "ParsBERT: فرمول‌ها", "<h3>۱. بردار ورودی</h3>"
        + math(r"h^{(0)}_i=\mathrm{LayerNorm}\big(e_{\text{token}}(w_i)+e_{\text{position}}(i)+e_{\text{segment}}(i)\big)")
        + "<h3>۲. توجه به خود (Self-Attention)</h3>"
        + math(r"Q=HW^{Q},\qquad K=HW^{K},\qquad V=HW^{V}")
        + math(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V,\qquad d_k=64")
        + "<p>هر زیرواژه با Query خودش می‌پرسد «به کدام‌ها نگاه کنم؟»، با Keyها مقایسه می‌کند و میانگین وزن‌دار Valueها را می‌گیرد.</p>"
        + "<h3>۳. چند سر و بقیه‌ی لایه</h3>"
        + math(r"\mathrm{MHA}(H)=\mathrm{Concat}(\text{head}_1,\dots,\text{head}_{12})\,W^{O}")
        + math(r"Z=\mathrm{LayerNorm}\big(H+\mathrm{MHA}(H)\big),\qquad H'=\mathrm{LayerNorm}\big(Z+\mathrm{FFN}(Z)\big)")
        + math(r"\mathrm{FFN}(z)=W_2\,\mathrm{GELU}(W_1 z+b_1)+b_2")
        + "<h3>۴. برچسب هر واژه</h3>"
        + math(r"z_t=W_c\,h^{(12)}_{f(t)}+b_c,\qquad p_t(y)=\frac{e^{z_t(y)}}{\sum_{y'=1}^{16}e^{z_t(y')}},\qquad \hat y_t=\mathrm{argmax}_y p_t(y)")
        + f"<p>{m('f(t)')} جای <b>اولین زیرواژه</b>ی واژه‌ی t است. {m('W_c')} ماتریس ۱۶×۷۶۸ است.</p>"))

    parts.append(card("bert-toy", "ParsBERT: دو مثال عددی کوچک", """
<p class="note">عددهای این دو مثال <b>ساختگی و کوچک</b>‌اند تا بشود حساب را با دست دنبال کرد. خروجی مدل نیستند.</p>
<h3>توجه با بردارهای دوبعدی</h3>
<p>یک Query و سه زیرواژه داریم:</p>"""
        + math(r"q=[1,0],\quad k_1=[1,0],\; k_2=[0,1],\; k_3=[1,1],\quad v_1=[2,0],\; v_2=[0,2],\; v_3=[1,1]")
        + "<p>ضرب داخلی و تقسیم بر ریشه‌ی ۲:</p>" + math(r"\frac{[\,q\!\cdot\! k_1,\; q\!\cdot\! k_2,\; q\!\cdot\! k_3\,]}{\sqrt{2}}=[0.707,\;0,\;0.707]")
        + "<p>softmax:</p>" + math(r"\frac{[e^{0.707},\,e^{0},\,e^{0.707}]}{2.028+1+2.028}=\frac{[2.028,\;1,\;2.028]}{5.056}=[0.401,\;0.198,\;0.401]")
        + "<p>خروجی، میانگین وزن‌دار Valueها:</p>" + math(r"0.401\,[2,0]+0.198\,[0,2]+0.401\,[1,1]=[1.203,\;0.797]")
        + "<h3>از امتیاز تا احتمال و خطا</h3><p>فرض کنید امتیاز سه برچسب NOUN، VERB و ADJ برای «خرید» این باشد:</p>"
        + math(r"z=[1.2,\;3.1,\;0.2]\;\Rightarrow\; e^{z}=[3.320,\;22.198,\;1.221],\quad \textstyle\sum=26.739")
        + math(r"p=[0.124,\;0.830,\;0.046],\qquad \text{loss}=-\ln p(\text{VERB})=-\ln 0.830=0.186")
        + "<p>اگر مدل به برچسب درست احتمال نزدیک ۱ بدهد، خطا نزدیک صفر است.</p>"))

    parts.append(card("bert-live", "ParsBERT: روی جمله‌ی شما", '<div id="mp-bert-demo"></div>'))

    parts.append(card("bert-train", "ParsBERT: تنظیم دقیق", "<p>تابع خطا میانگین آنتروپی متقاطع روی زیرواژه‌های اول است. بقیه‌ی زیرواژه‌ها برچسب <bdi>-100</bdi> دارند و حساب نمی‌شوند.</p>"
        + math(r"\mathcal{L}=-\frac{1}{|S|}\sum_{t\in S}\log p_t\big(y_t^{\text{gold}}\big)")
        + table(["تنظیم", "مقدار"], [["بهینه‌ساز", "<bdi>AdamW</bdi>، weight decay برابر ۰٫۰۱"], ["نرخ یادگیری", "<bdi>2×10⁻⁵</bdi>"],
                                      ["دور آموزش", "۳"], ["برش گرادیان", "۱٫۰"], ["سخت‌افزار", "Tesla T4 در Colab"],
                                      ["زمان آموزش", "۲٬۰۵۸ ثانیه (حدود ۳۴ دقیقه)"], ["بهترین Macro-F1 روی dev", "۰٫۸۹۷۷"]])))
    return "".join(parts)


def compare_page() -> str:
    return card("compare", "CRF در برابر ParsBERT", table(
        ["", "CRF", "ParsBERT"],
        [["سرنخ‌ها", "دستی و قابل خواندن", "یادگرفته‌شده"],
         ["دامنه‌ی نگاه هر واژه", "یک واژه قبل و بعد، به‌علاوه‌ی گذار برچسب", "کل جمله"],
         ["وابستگی برچسب‌ها", "صریح، با ماتریس T و Viterbi", "ضمنی؛ هر واژه جدا انتخاب می‌شود"],
         ["سخت‌افزار", "CPU معمولی", "حافظه و پردازش بیشتر"],
         ["توضیح‌پذیری", "زیاد: وزن هر سرنخ دیده می‌شود", "کم"],
         ["Accuracy روی test", "۹۶٫۰۲٪", "<b>۹۷٫۷۵٪</b>"],
         ["Macro-F1", "۸۹٫۰۱٪", "<b>۹۰٫۶۵٪</b>"],
         ["جمله‌ی کاملاً درست", "۵۸٫۷۶٪", "<b>۷۳٫۸۱٪</b>"]])
        + """<h3>پرسش‌های رایج</h3>
<details><summary>چرا روی ParsBERT لایه‌ی CRF نگذاشتید؟</summary><p>ممکن است کمک کند، ولی در این پروژه آموزش داده و اندازه‌گیری نشده است.</p></details>
<details><summary>چرا CRF با وجود دقت کمتر مانده؟</summary><p>سبک و سریع است و دلیل هر تصمیمش را می‌شود نشان داد.</p></details>
<details><summary>احتمال‌ها قابل اعتمادند؟</summary><p>برای CRF روی test خطای کالیبراسیون ۰٫۰۰۲۶ اندازه گرفته شده. برای ParsBERT اندازه‌گیری نشده، پس softmax آن را درصدِ درستی نخوانید.</p></details>
<details><summary>فرق CRF با HMM چیست؟</summary><p>HMM مولد است و احتمال واژه و برچسب با هم را مدل می‌کند. CRF تفکیکی است و مستقیم احتمال برچسب به شرط جمله را می‌دهد؛ برای همین هر تعداد سرنخ هم‌پوشان می‌پذیرد.</p></details>""")


def build() -> str:
    links = "".join(f'<a href="#mp-{a}" data-mp="{a}">{t}</a>' for a, t in (
        ("crf", "CRF"), ("crf-math", "فرمول‌های CRF"), ("crf-live", "مثال CRF"), ("bert", "ParsBERT"),
        ("bert-math", "فرمول‌های ParsBERT"), ("bert-toy", "مثال ParsBERT"), ("compare", "مقایسه")))
    return (f'{START}\n<section class="page stack" id="page-models">\n<h1>CRF و ParsBERT</h1>\n'
            f'<p class="muted">دو مدل اصلی پروژه: ایده، معماری، فرمول و مثال.</p>\n<nav class="mp-nav">{links}</nav>\n'
            f"{crf_page()}{bert_page()}{compare_page()}\n</section>\n{END}")


if __name__ == "__main__":
    source = PAGE.read_text(encoding="utf-8")
    block = build()
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    PAGE.write_text(pattern.sub(lambda _: block, source), encoding="utf-8")
    print(f"wrote {len(block)} characters into {PAGE.name}")
