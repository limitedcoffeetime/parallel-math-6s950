"""Writes the second short talk's slide files into project/. Run: python3 build.py
Numbers come from runs/ (see the scratchpad nums.py output recorded in the research notes, Dec 10)."""
import json, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project")
BLUE, DARK, GREY = "#1F5FA6", "#4A4A4A", "#C8C8C8"


def person(color, w=60, label="", cls=""):
    h = round(w * 100 / 72)
    c = f' class="{cls}"' if cls else ""
    a = f'aria-label="{label}"' if label else 'aria-hidden="true"'
    return (f'<svg{c} {a} width="{w}" height="{h}" viewBox="0 0 72 100"><circle cx="36" cy="22" r="18" fill="{color}"/>'
            f'<path d="M4 100 V74 a32 32 0 0 1 64 0 V100 Z" fill="{color}"/></svg>')


def sheet(kind="blue", w=52, label="", cls="sheet-row"):
    fill, stroke = {"blue": ("#EAF1FA", BLUE), "grey": ("#F7F7F7", GREY), "dark": ("#FFFFFF", DARK)}[kind]
    h = round(w * 66 / 52)
    a = f'aria-label="{label}"' if label else 'aria-hidden="true"'
    return (f'<svg class="{cls}" {a} width="{w}" height="{h}" viewBox="0 0 52 66">'
            f'<path d="M3 2 H36 L49 15 V64 H3 Z" fill="{fill}" stroke="{stroke}" stroke-width="3" stroke-linejoin="round"/>'
            f'<path d="M36 2 V15 H49" fill="none" stroke="{stroke}" stroke-width="3" stroke-linejoin="round"/>'
            f'<path d="M11 27 H41 M11 37 H41 M11 47 H31" fill="none" stroke="{stroke}" stroke-width="3" stroke-linecap="round"/></svg>')


def arrow(cls, extra=""):
    return (f'<svg class="{cls}" {extra} aria-hidden="true" width="64" height="24" viewBox="0 0 64 24">'
            f'<line x1="0" y1="12" x2="48" y2="12" stroke="#6B6B6B" stroke-width="4"/><polygon points="46,2 64,12 46,22" fill="#6B6B6B"/></svg>')


def studier(label, w=200):
    h = round(w * 140 / 200)
    return (f'<svg aria-label="{label}" width="{w}" height="{h}" viewBox="0 0 200 140"><g transform="translate(0,6) scale(1.34)">'
            f'<circle cx="36" cy="22" r="18" fill="{BLUE}"/><path d="M4 100 V74 a32 32 0 0 1 64 0 V100 Z" fill="{BLUE}"/></g>'
            f'<g transform="translate(112,58) scale(1.15)"><path d="M3 2 H36 L49 15 V64 H3 Z" fill="#EAF1FA" stroke="{BLUE}" stroke-width="3" stroke-linejoin="round"/>'
            f'<path d="M36 2 V15 H49" fill="none" stroke="{BLUE}" stroke-width="3" stroke-linejoin="round"/>'
            f'<path d="M11 27 H41 M11 37 H41 M11 47 H31" fill="none" stroke="{BLUE}" stroke-width="3" stroke-linecap="round"/></g>'
            f'<circle cx="150" cy="94" r="24" fill="#FFFFFF" fill-opacity="0.6" stroke="#1A1A1A" stroke-width="5"/>'
            f'<line x1="167" y1="111" x2="188" y2="132" stroke="#1A1A1A" stroke-width="9" stroke-linecap="round"/></svg>')


def sheets(pattern, w=52):
    return "".join(sheet({"B": "blue", "G": "grey", "D": "dark"}[c], w) for c in pattern)


S = {}

S["cover"] = """<section id="cover">
<div class="cover-col">
<hr class="bar">
<h1>Can a staircase of easier problems teach a small AI model what it never solved?</h1>
<p class="byline">David Delatorre</p>
<p class="byline-sub">Advisor: Prof. Yoon Kim · MIT CSAIL</p>
<p class="byline-sub">MIT SuperUROP · December 2026</p>
</div>
<aside>Hi, I’m David Delatorre, working with Professor Yoon Kim. My question: can a staircase of easier problems teach a small AI model to solve problems it never solved before?</aside>
</section>
"""

S["recap"] = f"""<section id="recap" class="foot num">
<h2>Recap: learning from its own attempts helped only where the model sometimes succeeded</h2>
<div class="recap">
<div class="recap-how">
<p class="duo-head">Self-training: the model studies its own solutions</p>
<div class="recap-fig">
<div class="recap-stage"><div class="recap-sheets">{sheets("BGBBG", 44)}</div><p class="recap-cap">32 attempts at<br>each problem</p></div>
{arrow("recap-arrow")}
<div class="recap-stage"><div class="recap-sheets">{sheets("BBB", 44)}</div><p class="recap-cap">keep the most<br>common answer</p></div>
{arrow("recap-arrow")}
<div class="recap-stage">{studier("The model studying the kept solutions", 150)}<p class="recap-cap">train on those<br>solutions</p></div>
</div>
<div class="recap-stat"><p class="stat-base">76%</p>{arrow("stat-arrow")}<p class="stat-after">80%</p><p class="duo-stat-label">correct in one attempt</p></div>
</div>
<div class="recap-who">
<p class="duo-head">Where the gain came from</p>
<div class="mini"><p class="grp-title">Problems it sometimes solved</p>
<div class="mini-line"><div class="bar-before" style="width:335px"></div><p class="grp-val-before">67% before</p></div>
<div class="mini-line"><div class="bar-after" style="width:375px"></div><p class="grp-val">75% after</p></div></div>
<div class="mini"><p class="grp-title">Problems it never solved</p>
<div class="mini-line"><div class="bar-before" style="width:0px"></div><p class="grp-val-before">0% before</p></div>
<div class="mini-line"><div class="bar-after" style="width:5px"></div><p class="grp-val">1% after</p></div></div>
</div>
</div>
<p class="point">A problem it never solves gives it no correct solution to learn from.</p>
<p class="credit">93 competition math problems (AIME, HMMT), Qwen3.5-9B; groups by how often the untrained model solved each in 32 attempts. Figure: author’s data, drawn with AI assistance (Claude).</p>
<aside>First, a recap. A small AI model can attempt a hard math problem thirty-two times, and its most common answer is usually right. We trained the model on its own solutions that reached that answer, and its accuracy in a single attempt rose from 76 to 80 percent. But the whole gain came from problems it already sometimes solved. Problems it never solved stayed at zero: there was no correct solution to learn from.</aside>
</section>
"""

S["staircase"] = f"""<section id="staircase" class="foot num">
<h2>Idea: a larger AI model writes a staircase of easier problems up to the hard one</h2>
<div class="stairs">
<div class="step-col rise" style="--i:0">
<p class="step-note">The small model starts here</p>
{person(DARK, 48, "The small model", "step-climber")}
<div class="step" style="height:190px">
<p class="step-n">Step 1 of 32</p>
<p class="step-q">Count the gaps between snakes</p>
</div>
</div>
<div class="step rise" style="height:268px; --i:1">
<p class="step-n">Step 16</p>
<p class="step-q">Chance that two gaps close</p>
</div>
<div class="step rise" style="height:346px; --i:2">
<p class="step-n">Step 30</p>
<p class="step-q">3 snakes: how long?</p>
</div>
<div class="step rise" style="height:424px; --i:3">
<p class="step-n">Step 32</p>
<p class="step-q">4 snakes: how long?</p>
</div>
<div class="step-top rise" style="height:500px; --i:4">
<p class="step-n-top">The real problem</p>
<p class="step-q">15 snakes: how long?</p>
</div>
</div>
<p class="credit">Example problem: HMMT (Harvard–MIT Mathematics Tournament), Feb 2025, no. 20; steps written by gpt-6.2-astra, paraphrased. Diagram: by the author, drawn with AI assistance (Claude).</p>
<aside>So we give it something to learn from. Take a problem it never solves: fifteen snakes move around a circle and merge when they touch. How long until one is left? A much larger AI model writes thirty-two easier problems that lead up to it, like a staircase. The first steps are easy for the small model, and each one is a little harder.</aside>
</section>
"""

stairs_icon = (f'<svg aria-label="The easier steps and their answers" width="132" height="110" viewBox="0 0 132 110">'
               f'<rect x="0" y="74" width="40" height="36" fill="#EFEFEF"/><rect x="0" y="70" width="40" height="5" fill="{DARK}"/>'
               f'<rect x="46" y="44" width="40" height="66" fill="#EFEFEF"/><rect x="46" y="40" width="40" height="5" fill="{DARK}"/>'
               f'<rect x="92" y="14" width="40" height="96" fill="#EFEFEF"/><rect x="92" y="10" width="40" height="5" fill="{DARK}"/></svg>')
funnel_small = ('<svg class="funnel-small" aria-hidden="true" width="300" height="26" viewBox="0 0 300 26">'
                '<polygon points="0,0 300,0 232,26 68,26" fill="#DDDDDD"/></svg>')

S["climb"] = f"""<section id="climb" class="foot num">
<h2>Method: the student climbs with the lower steps in view, then studies its own solutions</h2>
<div class="climb">
<div class="stage" style="width:340px">
<p class="stage-label">It solves each step with the easier steps in view</p>
<div class="stage-fig">{stairs_icon}{person(DARK, 72, "The small model before training")}{sheet("dark", 52, "Its written solution")}</div>
</div>
{arrow("stage-arrow rise", 'style="--i:1"')}
<div class="stage rise" style="width:380px; --i:1">
<p class="stage-label">Keep solutions that reach the larger model’s answer</p>
<div class="stage-fig"><div class="sift-small"><div class="recap-sheets">{sheets("BGBBG", 44)}</div>{funnel_small}<div class="recap-sheets">{sheets("BBB", 44)}</div></div></div>
</div>
{arrow("stage-arrow rise", 'style="--i:2"')}
<div class="stage rise" style="width:280px; --i:2">
<p class="stage-label">It studies them, to solve each step alone</p>
<div class="stage-fig">{studier("The student studying its kept solutions", 200)}</div>
</div>
{arrow("stage-arrow rise", 'style="--i:3"')}
<div class="stage rise" style="width:320px; --i:3">
<p class="stage-label">Then it gets the real problem, with no staircase</p>
<div class="stage-fig"><div class="exam-fig"><div class="pupil">{person(DARK, 60, "Teacher")}<p class="pupil-off">Teacher</p></div>{arrow("duo-arrow")}<div class="pupil">{person(BLUE, 60, "The trained student")}{sheet("blue", 52, "One written solution", "sheet")}</div></div></div>
</div>
</div>
<p class="duo-note">One student is trained per staircase. An earlier version, in which the model solved every step with nothing in view, gave no gain (6 vs 5 correct of 224 attempts).</p>
<p class="point">The staircase is used only in training. The test is the real problem, alone.</p>
<p class="credit">Diagram: by the author, drawn with AI assistance (Claude).</p>
<aside>Here is the method. The small model, our student, works up the staircase. On each harder step, it may look at the easier steps and their answers. We keep its solutions that reach the larger model’s answer. Then it studies those solutions, learning to solve each step with nothing in view. Finally we give it the real problem, alone, with no staircase. An earlier version, where it solved every step unaided, did not help.</aside>
</section>
"""

PX = 9  # pixels per percentage point
gains = [("HMMT Feb 2025, no. 20", 0, 28), ("HMMT Feb 2026, no. 7", 0, 16), ("AIME 2025, no. 14", 1, 23),
         ("HMMT Feb 2026, no. 18", 2, 20), ("SMT 2025, no. 53", 3, 38), ("HMMT Feb 2025, no. 30", 6, 59)]
rows = ""
for i, (n, b, a) in enumerate(gains):
    rows += (f'<div class="gain-line rise" style="--i:{i}"><p class="gain-name">{n}</p><div class="gain-bars">'
             f'<div class="gain-bar"><div class="g-before" style="width:{b * PX}px"></div><p class="g-val-before">{b}%</p></div>'
             f'<div class="gain-bar"><div class="g-after" style="width:{a * PX}px"></div><p class="g-val">{a}%</p></div></div></div>\n')
sq = lambda c, n: '<div class="sq-row">' + f'<div class="{c}"></div>' * n + "</div>"

S["gains"] = f"""<section id="gains" class="foot num">
<h2>Result: with a staircase, the model began solving problems it almost never solved</h2>
<div class="gain-row">
<div class="gain-chart">
<div class="gain-legend"><div class="sw-before"></div><p>Before training</p><div class="sw-after"></div><p>After training on its staircase</p></div>
{rows}</div>
<div class="tally22">
<p class="tally-head">All 22 problems that got a staircase</p>
{sq("sq-gain", 6)}<p class="sq-cap"><b>6</b> improved clearly (shown left)</p>
{sq("sq-flat", 7)}<p class="sq-cap"><b>7</b> showed no clear change</p>
{sq("sq-zero", 9)}<p class="sq-cap"><b>9</b> are still never solved</p>
</div>
</div>
<p class="point">The snakes problem (top row): 0 correct in 128 attempts before, 36 after.</p>
<p class="credit">Share of attempts correct on the real problem asked alone, 32 to 128 attempts per bar, Qwen3.5-9B. “Clearly”: unlikely to be chance (p &lt; 0.01). Contests: AIME, HMMT, SMT, CMIMC. Figure: author’s data, drawn with AI assistance (Claude).</p>
<aside>Did it work? On some problems, clearly. The snakes problem went from zero correct in 128 attempts to more than one in four. In all, six of twenty-two problems improved clearly, and plain self-training without a staircase did not do this. But seven showed no clear change, and nine are still never solved.</aside>
</section>
"""

LP = 70  # pixels per percentage point on the limit chart
S["limit"] = f"""<section id="limit" class="foot num">
<h2>Limit: each staircase helped only the problem it was built for</h2>
<div class="limit">
<div class="limit-chart">
<p class="limit-head">Correct attempts on the 7 hardest test problems</p>
<div class="lim-row"><p class="lim-name">Before training</p><div class="bar-base" style="width:{round(2.2 * LP)}px"></div><p class="bar-val">2%</p></div>
<div class="lim-row rise" style="--i:1"><p class="lim-name">Trained on the problem’s own staircase</p><div class="bar-one" style="width:{round(8.0 * LP)}px"></div><p class="bar-val">8%</p></div>
<div class="lim-row rise" style="--i:2"><p class="lim-name">Trained on 18 other staircases</p><div class="bar-other" style="width:{round(2.7 * LP)}px"></div><p class="bar-val">3%</p></div>
<p class="bar-note">A student trained on one staircase also did no better on two other staircase problems: 9 correct of 192 attempts, against 10 before training.</p>
</div>
<div class="recite rise" style="--i:3">
<p class="limit-head">Why: it recites a staircase from memory</p>
<div class="paper"><p class="paper-tag">From one of its answers</p><p class="paper-quote">“Given the pattern of the warm-ups, particularly Warm-up 26, the answer is likely 2.”</p></div>
<p class="recite-note">No warm-up problems were shown. 68 of its 224 answers refer to them.</p>
</div>
</div>
<p class="point">It learned to recall its staircase, not a skill that carries over.</p>
<p class="credit">Bars: 5, 18 and 6 correct of 224 attempts (7 problems, 32 attempts each), asked alone, Qwen3.5-9B. The 18-staircase student is a small first version. Figure: author’s data, drawn with AI assistance (Claude).</p>
<aside>Here is the limit. On our seven hardest test problems, the model was right 2 percent of the time. Students trained on each problem’s own staircase: 8 percent. But one student trained on eighteen other staircases: 3 percent, no better than before. Reading its answers shows why. It refers to warm-up problems that were never shown. It learned to recall its staircase, not a general skill.</aside>
</section>
"""

S["close"] = """<section id="close" class="num">
<h2>Summary: a staircase unlocks single problems, but the skill does not yet transfer</h2>
<ul class="points">
<li><b>Result:</b> 6 of 22 hard problems improved clearly, three of them from almost never solved.</li>
<li><b>Limit:</b> no gain on problems without their own staircase.</li>
<li><b>Next step:</b> train on solutions that stand alone, and let the small model write its own staircase.</li>
</ul>
<p class="thanks">Thank you</p>
<p class="ack">Thanks to Prof. Yoon Kim, Wei-Tung Chen and MIT SuperUROP.</p>
<aside>To summarize: a staircase of easier problems lets a small model solve some problems it never solved before. That raises its ceiling, one problem at a time. But so far the gain stays with that one problem. Next, we will train on solutions that do not mention the staircase, and test whether the small model can build the staircase itself. Thank you.</aside>
</section>
"""

ORDER = ["cover", "recap", "staircase", "climb", "gains", "limit", "close"]
WPM = 145
t = 0
for k in ORDER:
    html = S[k]
    a0, a1 = html.index("<aside>") + 7, html.index("</aside>")
    words = len(html[a0:a1].split())
    sec = words * 60 / WPM
    stamp = f"{int(t // 60)}:{int(t % 60):02d} to {int((t + sec) // 60)}:{int((t + sec) % 60):02d}. "
    t += sec
    open(os.path.join(D, "slides", k + ".html"), "w").write(html[:a0] + stamp + html[a0:])
    print(f"{k:10s} {words:3d} words  ends {int(t // 60)}:{int(t % 60):02d}")
print("total", sum(len(S[k][S[k].index('<aside>') + 7:S[k].index('</aside>')].split()) for k in ORDER), "words")

deck = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-10T19:08:32Z"}, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
        "title": "Can a staircase of easier problems teach a small AI model what it never solved?",
        "order": ORDER, "cover": "cover",
        "sections": {
            "recap": {"description": "Self-training on its own most common answers raised one-attempt accuracy from 76% to 80%, but only on problems the model sometimes solved.", "start": "cover"},
            "method": {"description": "A larger AI model writes a staircase of 32 easier problems; the small model climbs it with the lower steps in view and trains on its own kept solutions.", "start": "staircase"},
            "results": {"description": "6 of 22 staircase problems improved clearly, 9 are still never solved, and the gain did not carry over to problems without their own staircase.", "start": "gains"}},
        "faces": {"inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap"}},
        "designSystems": []}
json.dump(deck, open(os.path.join(D, "deck.json"), "w"), ensure_ascii=False, separators=(",", ":"))
