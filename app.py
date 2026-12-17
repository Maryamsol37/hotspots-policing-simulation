"""Hot spots policing simulator - GUI for the ABM and the system dynamics model.

Run:   python app.py
Needs: Python 3.9+ with numpy, pandas, matplotlib (tkinter comes with Python).

Every constant of both models is an input on the left. Inputs on the
"Both models" tab are used by both models, so the two models always run on the
same district, grid, data, police and policy assumptions.

Run ABM plays the ABM on the District 11 map as it runs (NetLogo style) and
logs the run; Run SD draws the SD model's graphs as it is solved.
"""
import csv
import os
import queue
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
import matplotlib
import matplotlib.patches
import matplotlib.ticker
matplotlib.use("TkAgg")
from cycler import cycler
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from hps import params as PRM
from hps import experiments as EXP
from hps import sd as SD
from hps import abm as ABM
from hps.metrics import SERIES
from hps.world import get_world

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")

# ---------------------------------------------------------------- look and feel
T = dict(bg="#f1f4f9", card="#ffffff", border="#e2e8f0", text="#0f172a", muted="#64748b",
         subtle="#94a3b8", accent="#2563eb", accent_hover="#1d4ed8", accent_soft="#dbeafe",
         header="#0f172a", header2="#1e293b", header_text="#f8fafc", header_muted="#94a3b8",
         danger="#dc2626", select="#e0ebff", tip="#1e293b")
COLORS = {"ABM": "#2563eb", "SD": "#e11d48", "Observed": "#334155"}
PALETTE = ["#2563eb", "#e11d48", "#0d9488", "#f59e0b", "#7c3aed", "#64748b", "#db2777", "#65a30d"]
AGENT = dict(citizen="#22a06b", waiting="#f59e0b", motivated="#e11d48", police="#1d4ed8",
             hs_police="#7c3aed", guard="#60a5fa", hotspot="#15803d", rob_new="#facc15",
             rob_old="#111827", rob_line="#dc2626", map_bg="#f8f7f3")
HEAT = LinearSegmentedColormap.from_list("heat", ["#ffffff", "#fde68a", "#fb923c", "#dc2626", "#7f1d1d"])
SUMMARY_COLS = ("robberies", "hot spots", "inner buffer", "outer buffer", "rest of district",
                "arrests", "per 100k residents per year", "share on top 5% cells",
                "observed robberies")
FONT = "TkDefaultFont"

# patrol scenarios of Weisburd et al. (2017); "Custom" = whatever the hot spot inputs say
SCENARIOS = {
    "No police": dict(patrol_share=0.0, hs_officer_share=0.0),
    "Random patrol": dict(hs_officer_share=0.0),
    "Low intensity at hot spots": dict(hs_officer_share=1 / 3, hs_time_share=0.5),
    "High intensity at hot spots": dict(hs_officer_share=0.5, hs_time_share=1.0),
}
SCENARIO_HELP = (
    "Patrol scenario of Weisburd et al. (2017). Choosing one sets the police inputs on the left "
    "(they turn blue), and Run ABM / Run SD then run that scenario.\n\n"
    "No police: no officers at all.\nRandom patrol: every patrol officer patrols a random cell of "
    "their beat (the default).\nLow intensity: 1/3 of patrol officers spend half their time at hot spots.\n"
    "High intensity: 1/2 of patrol officers stay at hot spots all the time.\n"
    "Custom: you changed the hot spot inputs by hand.")


def scenario_of(p):
    """Name of the patrol scenario that the inputs p describe."""
    if p.get("patrol_share", 0.7) == 0:
        return "No police"
    hs, ts = p.get("hs_officer_share", 0), p.get("hs_time_share", 1)
    if hs == 0:
        return "Random patrol"
    if abs(hs - 1 / 3) < 1e-3 and abs(ts - 0.5) < 1e-9:
        return "Low intensity at hot spots"
    if abs(hs - 0.5) < 1e-9 and abs(ts - 1.0) < 1e-9:
        return "High intensity at hot spots"
    return "Custom"

matplotlib.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cbd5e1", "axes.labelcolor": "#334155", "xtick.color": "#64748b",
    "ytick.color": "#64748b", "axes.grid": True, "grid.color": "#e8edf3", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    "axes.prop_cycle": cycler(color=PALETTE), "figure.facecolor": "white", "axes.facecolor": "white",
    "lines.linewidth": 1.6, "text.color": "#0f172a",
})


def apply_theme(root):
    """A flat, light theme on top of ttk's 'clam'."""
    global FONT
    fams = set(tkfont.families(root))
    FONT = next((f for f in ("Segoe UI", "Inter", "Helvetica Neue", "Ubuntu", "Cantarell",
                             "DejaVu Sans", "Arial") if f in fams), "TkDefaultFont")
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        try:
            tkfont.nametofont(name).configure(family=FONT, size=10)
        except tk.TclError:
            pass
    F = FONT
    root.configure(bg=T["bg"])
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=T["bg"], foreground=T["text"], font=(F, 10), bordercolor=T["border"],
                 lightcolor=T["border"], darkcolor=T["border"], troughcolor=T["border"],
                 focuscolor=T["accent"], selectbackground=T["accent"], selectforeground="white")
    for name, bg in (("TFrame", T["bg"]), ("Card.TFrame", T["card"]), ("Header.TFrame", T["header"])):
        st.configure(name, background=bg)
    st.configure("TLabel", background=T["bg"], foreground=T["text"])
    st.configure("Card.TLabel", background=T["card"])
    st.configure("Muted.TLabel", background=T["bg"], foreground=T["muted"], font=(F, 9))
    st.configure("CardMuted.TLabel", background=T["card"], foreground=T["muted"], font=(F, 9))
    st.configure("Info.TLabel", background=T["card"], foreground=T["subtle"], font=(F, 9))
    st.configure("CardTitle.TLabel", background=T["card"], foreground=T["text"], font=(F, 10, "bold"))
    st.configure("Section.TLabel", background=T["bg"], foreground=T["text"], font=(F, 12, "bold"))
    st.configure("Changed.TLabel", background=T["card"], foreground=T["accent"], font=(F, 10, "bold"))
    st.configure("Error.TLabel", background=T["card"], foreground=T["danger"], font=(F, 10, "bold"))
    st.configure("HeaderTitle.TLabel", background=T["header"], foreground=T["header_text"],
                 font=(F, 15, "bold"))
    st.configure("HeaderSub.TLabel", background=T["header"], foreground=T["header_muted"], font=(F, 10))
    st.configure("Stat.TLabel", background=T["card"], foreground=T["text"], font=(F, 15, "bold"))
    st.configure("StatCap.TLabel", background=T["card"], foreground=T["muted"], font=(F, 8, "bold"))
    st.configure("Status.TLabel", background=T["card"], foreground=T["muted"], font=(F, 9))
    # buttons
    st.configure("TButton", background=T["card"], foreground=T["text"], bordercolor=T["border"],
                 lightcolor=T["card"], darkcolor=T["card"], padding=(12, 6), relief="flat", focusthickness=0)
    st.map("TButton", background=[("disabled", T["bg"]), ("pressed", T["border"]), ("active", "#f1f5f9")],
           foreground=[("disabled", T["subtle"])])
    st.configure("Accent.TButton", background=T["accent"], foreground="white", bordercolor=T["accent"],
                 lightcolor=T["accent"], darkcolor=T["accent"], font=(F, 10, "bold"))
    st.map("Accent.TButton", background=[("disabled", "#93c5fd"), ("pressed", T["accent_hover"]),
                                         ("active", T["accent_hover"])], foreground=[("disabled", "white")])
    for name, fg, border in (("Header.TButton", T["header_text"], "#334155"),
                             ("HeaderDanger.TButton", "#fca5a5", "#7f1d1d")):
        st.configure(name, background=T["header2"], foreground=fg, bordercolor=border,
                     lightcolor=T["header2"], darkcolor=T["header2"], padding=(14, 7), font=(F, 10, "bold"))
        st.map(name, background=[("disabled", T["header2"]), ("pressed", "#475569"), ("active", "#334155")],
               foreground=[("disabled", "#475569")])
    st.configure("HeaderAccent.TButton", background=T["accent"], foreground="white", bordercolor=T["accent"],
                 lightcolor=T["accent"], darkcolor=T["accent"], padding=(16, 7), font=(F, 10, "bold"))
    st.map("HeaderAccent.TButton", background=[("disabled", "#1e3a8a"), ("pressed", T["accent_hover"]),
                                               ("active", T["accent_hover"])],
           foreground=[("disabled", "#64748b")])
    # fields
    st.configure("TEntry", fieldbackground="white", bordercolor=T["border"], lightcolor=T["border"],
                 darkcolor=T["border"], padding=(6, 3))
    st.map("TEntry", bordercolor=[("focus", T["accent"])], lightcolor=[("focus", T["accent"])])
    st.configure("TCombobox", fieldbackground="white", background="white", bordercolor=T["border"],
                 lightcolor=T["border"], darkcolor=T["border"], arrowcolor=T["muted"], padding=(6, 3))
    st.map("TCombobox", fieldbackground=[("readonly", "white")], selectbackground=[("readonly", "white")],
           selectforeground=[("readonly", T["text"])], bordercolor=[("focus", T["accent"])])
    root.option_add("*TCombobox*Listbox.background", "white")
    root.option_add("*TCombobox*Listbox.selectBackground", T["accent"])
    root.option_add("*TCombobox*Listbox.font", (F, 10))
    for name, bg in (("TCheckbutton", T["card"]), ("Bg.TCheckbutton", T["bg"])):
        st.configure(name, background=bg, indicatorbackground="white", indicatorforeground="white",
                     indicatormargin=(0, 0, 6, 0))
        st.map(name, background=[("active", bg)],
               indicatorbackground=[("selected", T["accent"]), ("active", T["accent_soft"])])
    st.configure("Horizontal.TScale", background=T["card"], troughcolor=T["border"], bordercolor=T["card"],
                 lightcolor=T["accent"], darkcolor=T["accent"])
    # notebooks
    st.configure("TNotebook", background=T["bg"], borderwidth=0, tabmargins=(0, 4, 0, 0),
                 bordercolor=T["bg"], lightcolor=T["bg"], darkcolor=T["bg"])
    st.configure("TNotebook.Tab", background=T["bg"], foreground=T["muted"], padding=(14, 7),
                 borderwidth=0, bordercolor=T["bg"], lightcolor=T["bg"], font=(F, 10))
    st.map("TNotebook.Tab", background=[("selected", T["card"]), ("active", "#e8edf5")],
           foreground=[("selected", T["accent"])], lightcolor=[("selected", T["card"])],
           font=[("selected", (F, 10, "bold"))])
    # tables, bars
    st.configure("Treeview", background="white", fieldbackground="white", rowheight=26,
                 bordercolor=T["border"], lightcolor=T["border"], darkcolor=T["border"])
    st.map("Treeview", background=[("selected", T["select"])], foreground=[("selected", T["text"])])
    st.configure("Treeview.Heading", background="#f8fafc", foreground=T["muted"], relief="flat",
                 font=(F, 9, "bold"), padding=(6, 6), bordercolor=T["border"])
    st.map("Treeview.Heading", background=[("active", "#eef2f7")])
    st.configure("Horizontal.TProgressbar", troughcolor=T["border"], background=T["accent"],
                 bordercolor=T["card"], lightcolor=T["accent"], darkcolor=T["accent"], thickness=6)
    st.configure("Vertical.TScrollbar", background=T["bg"], troughcolor=T["bg"], bordercolor=T["bg"],
                 lightcolor=T["bg"], darkcolor=T["bg"], arrowcolor=T["subtle"], gripcount=0)
    st.map("Vertical.TScrollbar", background=[("active", T["border"])])
    st.configure("TPanedwindow", background=T["bg"])
    st.configure("Sash", sashthickness=6, gripcount=0, background=T["bg"])
    st.configure("TSeparator", background=T["border"])
    return F


# ---------------------------------------------------------------- small widgets
class Tooltip:
    """Hover card with an input's meaning, default and source."""

    def __init__(self, widget, text):
        self.widget, self.text, self.tip, self.job = widget, text, None, None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def _schedule(self, _):
        self.job = self.widget.after(350, self.show)

    def show(self):
        if not self.text or self.tip:
            return
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", background=T["tip"], foreground="#f8fafc",
                 wraplength=380, font=(FONT, 9), padx=10, pady=8).pack()

    def hide(self, _=None):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


def card(parent, padding=12, **pack):
    """A white panel with a thin border."""
    outer = tk.Frame(parent, bg=T["card"], highlightthickness=1, highlightbackground=T["border"],
                     highlightcolor=T["border"], bd=0)
    if pack:
        outer.pack(**pack)
    inner = ttk.Frame(outer, style="Card.TFrame", padding=padding)
    inner.pack(fill="both", expand=True)
    return inner


def stat(parent, caption, value="-"):
    """A small number tile in a row of equal tiles; returns its StringVar."""
    col = len(parent.grid_slaves(row=0))
    parent.columnconfigure(col, weight=1, uniform="tiles")
    f = card(parent, padding=(12, 8))
    f.master.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
    ttk.Label(f, text=caption.upper(), style="StatCap.TLabel").pack(anchor="w")
    var = tk.StringVar(value=value)
    ttk.Label(f, textvariable=var, style="Stat.TLabel", width=1).pack(anchor="w", fill="x")
    return var


def text_box(parent, height=10):
    return tk.Text(parent, wrap="word", height=height, font=("Consolas", 9), bg="white", fg=T["text"],
                   relief="flat", highlightthickness=1, highlightbackground=T["border"],
                   highlightcolor=T["accent"], padx=10, pady=8, insertbackground=T["text"])


class ScrollFrame(ttk.Frame):
    def __init__(self, parent, width=430):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, width=width, bg=T["bg"], bd=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, padding=(2, 4, 8, 4))
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(win, width=e.width))
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.bind_all_wheel()

    def bind_all_wheel(self):
        def on(_):
            self.canvas.bind_all("<MouseWheel>", self._wheel)
            self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
            self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))

        def off(_):
            for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.canvas.unbind_all(ev)
        self.bind("<Enter>", on)
        self.bind("<Leave>", off)

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 120) or (-1 if e.delta > 0 else 1), "units")


class PlotTab(ttk.Frame):
    def __init__(self, parent, figsize=(9, 6.5), toolbar=True):
        super().__init__(parent)
        box = card(self, padding=6, fill="both", expand=True)
        self.fig = Figure(figsize=figsize, dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=box)
        if toolbar:
            tb = NavigationToolbar2Tk(self.canvas, box, pack_toolbar=False)
            tb.configure(background=T["card"])
            for child in tb.winfo_children():
                try:
                    child.configure(background=T["card"])
                except tk.TclError:
                    pass
            tb.update()
            tb.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self):
        self.canvas.draw_idle()

    def placeholder(self, text):
        self.fig.clear()
        self.fig.text(0.5, 0.5, text, ha="center", va="center", color=T["subtle"], fontsize=11)
        self.draw()


def page_intro(parent, title, text):
    ttk.Label(parent, text=title, style="Section.TLabel").pack(anchor="w", padx=4, pady=(8, 0))
    ttk.Label(parent, text=text, style="Muted.TLabel", wraplength=1000, justify="left").pack(
        anchor="w", padx=4, pady=(2, 8))


# ---------------------------------------------------------------- live ABM view
class LiveTab(ttk.Frame):
    """NetLogo-style view of the ABM: a fixed District 11 map with the agents moving on it.

    Run ABM plays run 1 here. Each model tick is shown as a few animation frames in which
    every agent walks from where it was to where it is now. The map is drawn once; only
    the agents are redrawn (blitting). Every robbery leaves a mark that stays for the run.
    """

    STREET_STYLE = {
        "motorway": ("#a8a29e", 1.8), "primary": ("#b8b2ab", 1.3), "secondary": ("#c9c4bd", 1.0),
        "tertiary": ("#d6d1ca", 0.8), "residential": ("#e2ddd6", 0.5),
    }
    # speed: name, ticks per move, animation frames per move, delay between frames (ms)
    SPEEDS = {1: ("Slow", 1, 10, 30), 2: ("Relaxed", 1, 6, 20), 3: ("Normal", 2, 4, 12),
              4: ("Fast", 6, 2, 5), 5: ("Very fast", 24, 1, 1), 6: ("Fastest", 96, 1, 1)}
    RECENT_TICKS = 24          # robberies of the last 24 h are drawn large, with offender line

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.sim = None
        self.running = False
        self.on_done = None
        self.bg = None
        self.animated = []

        bar = card(self, padding=(10, 8), fill="x", pady=(8, 8))
        self.pause_btn = ttk.Button(bar, text="Pause", command=self.toggle, state="disabled", width=9)
        self.pause_btn.pack(side="left")
        self.step_btn = ttk.Button(bar, text="Step 1 hour", command=self.step_once, state="disabled")
        self.step_btn.pack(side="left", padx=(6, 0))
        ttk.Label(bar, text="Speed", style="CardMuted.TLabel").pack(side="left", padx=(18, 6))
        self.speed = tk.IntVar(value=4)
        self.speed_name = tk.StringVar(value=self.SPEEDS[4][0])
        sc = ttk.Scale(bar, from_=1, to=6, orient="horizontal", length=150,
                       command=lambda v: self._set_speed(v))
        sc.set(4)
        sc.pack(side="left")
        ttk.Label(bar, textvariable=self.speed_name, style="Card.TLabel", width=9).pack(side="left", padx=6)
        self.show_cit = tk.BooleanVar(value=True)
        self.show_guard = tk.BooleanVar(value=True)
        self.show_old = tk.BooleanVar(value=True)
        for text, var in (("Citizens", self.show_cit), ("Deterrence areas", self.show_guard),
                          ("Earlier robberies", self.show_old)):
            ttk.Checkbutton(bar, text=text, variable=var, command=self._redraw).pack(side="left", padx=(10, 0))

        stats = ttk.Frame(self)
        stats.pack(fill="x", pady=(0, 8))
        self.v_time = stat(stats, "Date and time")
        self.v_rob = stat(stats, "Robberies so far")
        self.v_obs = stat(stats, "Observed by this date")
        self.v_mot = stat(stats, "Motivated offenders out")
        self.v_pol = stat(stats, "Officers / at hot spots")

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=3)
        body.add(right, weight=1)
        mbox = card(left, padding=4, fill="both", expand=True, padx=(0, 4))
        self._legend(mbox)
        self.fig = Figure(figsize=(7.5, 6.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=mbox)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.fig.text(0.5, 0.5, "Press  Run ABM  to watch the model on the District 11 map",
                      ha="center", va="center", color=T["subtle"], fontsize=12)

        self.side = PlotTab(right, (3.4, 4.6), toolbar=False)
        self.side.pack(fill="both", expand=True, padx=(4, 0))
        feed = card(right, padding=8, fill="both", expand=True, padx=(4, 0), pady=(8, 0))
        ttk.Label(feed, text="Robbery feed", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(feed, text="Newest first. Every robbery also stays on the map.",
                  style="CardMuted.TLabel").pack(anchor="w", pady=(0, 4))
        cols = ("when", "beat", "offender", "people")
        self.feed = ttk.Treeview(feed, columns=cols, show="headings", height=7)
        for c, w_, txt in zip(cols, (120, 50, 70, 60), ("When", "Beat", "Offender", "In cell")):
            self.feed.heading(c, text=txt)
            self.feed.column(c, width=w_, anchor="w")
        self.feed.pack(fill="both", expand=True)

    def _legend(self, parent):
        """Legend as its own strip under the map, so it never covers the map."""
        items = [("dot", AGENT["citizen"], "citizen out"), ("dot", AGENT["waiting"], "offender, waiting"),
                 ("dot", AGENT["motivated"], "offender, motivated"), ("square", AGENT["police"], "officer, random patrol"),
                 ("tri", AGENT["hs_police"], "officer at hot spot"), ("star", AGENT["rob_new"], "robbery, last 24 h"),
                 ("star", AGENT["rob_old"], "earlier robbery (stays)"), ("box", AGENT["hotspot"], "hot spot cell"),
                 ("fill", AGENT["guard"], "within 329 ft of an officer")]
        strip = ttk.Frame(parent, style="Card.TFrame", padding=(6, 6, 6, 2))
        strip.pack(side="bottom", fill="x")
        cells = []
        for kind, col, text in items:
            cell = ttk.Frame(strip, style="Card.TFrame")
            cells.append(cell)
            c = tk.Canvas(cell, width=16, height=16, bg=T["card"], highlightthickness=0)
            c.pack(side="left")
            if kind == "dot":
                c.create_oval(4, 4, 12, 12, fill=col, outline="")
            elif kind == "square":
                c.create_rectangle(3, 3, 13, 13, fill=col, outline="white")
            elif kind == "tri":
                c.create_polygon(8, 2, 14, 14, 2, 14, fill=col, outline="")
            elif kind == "star":
                import math as _m
                pts = []
                for k in range(10):
                    r = 7 if k % 2 == 0 else 3
                    a = _m.pi / 2 + k * _m.pi / 5
                    pts += [8 + r * _m.cos(a), 9 - r * _m.sin(a)]
                c.create_polygon(pts, fill=col, outline="#1c1917" if col == AGENT["rob_new"] else "")
            elif kind == "box":
                c.create_rectangle(2, 2, 14, 14, outline=col, fill="#d3e6d9", width=2)
            else:
                c.create_rectangle(1, 3, 15, 13, fill="#c6dcf7", outline="")
            ttk.Label(cell, text=text, style="CardMuted.TLabel").pack(side="left", padx=(3, 0))

        def reflow(event=None):
            width = strip.winfo_width()
            item = max(c.winfo_reqwidth() for c in cells) + 14
            cols = max(1, width // item) if width > 1 else 3
            if getattr(strip, "_cols", None) == cols:
                return
            strip._cols = cols
            for i, c in enumerate(cells):
                c.grid(row=i // cols, column=i % cols, sticky="w", padx=(0, 14), pady=1)
        reflow()
        strip.bind("<Configure>", reflow)

    # ------------------------------------------------------------ public
    def active(self):
        return self.sim is not None and not self.sim.done

    def begin(self, p, on_done):
        """Set up run 1 of the ABM from the inputs and play it. on_done(result or None)."""
        self.inputs, self.on_done = p, on_done
        q = PRM.full(p)
        self.app.status.set("Preparing the ABM...")
        self.update_idletasks()
        self.w = get_world(q, self.app.log)
        self.sim = ABM.ABM(self.w, q["seed"])
        g = self.w.grid
        half = g["cell"] * 0.45
        self.off = (self.sim.jitter - 0.5) * 2 * half      # fixed position of each person inside a cell
        self.cxy = np.column_stack([g["x"], g["y"]])
        self.recent = []                                    # [step_no, offender xy, victim xy]
        self.old_xy = np.zeros((0, 2))
        self.tick_robs = []
        self.cum_days, self.cum_rob = [], []
        self.prev_pol = (np.zeros((0, 2)), np.zeros((0, 2)))
        self.banner_until = -1
        self.anim = None
        self.feed.delete(*self.feed.get_children())
        self.obs = self.w.observed(self.sim.days)
        self._setup_map()
        self._setup_side()
        self.sim.step(keep_snapshot=True)
        self._prepare_move(prev_xy=None)
        self._update_side(force=True)
        self._draw_frame(1.0)
        self.running = True
        self.frame = 0
        self.pause_btn.configure(text="Pause", state="normal")
        self.step_btn.configure(state="disabled")
        self.app.status.set(f"ABM running: {scenario_of(p)} (run 1, shown live)")
        self.after(10, self.loop)

    def stop(self):
        """Abort the live run."""
        if self.active():
            self.running = False
            self.w.set_hotspots(self.sim.init_hs)
            self.sim = None
            self._buttons_idle()
            cb, self.on_done = self.on_done, None
            if cb:
                cb(None)

    # ------------------------------------------------------------ drawing set-up
    def _set_speed(self, v):
        k = int(round(float(v)))
        self.speed.set(k)
        self.speed_name.set(self.SPEEDS[k][0])

    def _setup_map(self):
        w, g = self.w, self.w.grid
        fig = self.fig
        fig.clear()
        ax = self.ax = fig.add_axes([0.01, 0.01, 0.98, 0.93])
        pts = np.vstack(w.rings)
        pad = g["cell"]
        ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
        ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_facecolor(AGENT["map_bg"])
        streets = w.streets()
        parks = [xy for k, xy in streets if k == "park" and len(xy) >= 4]
        if parks:
            ax.add_collection(PolyCollection(parks, facecolors="#dcefd8", edgecolors="none", zorder=0))
        for kind, (col, lw) in self.STREET_STYLE.items():
            segs = [xy for k, xy in streets if k == kind]
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, zorder=1))
        rail = [xy for k, xy in streets if k == "rail"]
        if rail:
            ax.add_collection(LineCollection(rail, colors="#a8a29e", linewidths=0.7,
                                             linestyles=(0, (4, 2)), zorder=1))
        h = g["cell"]
        for c in w.hotspots:
            ax.add_patch(matplotlib.patches.Rectangle((g["x"][c] - h / 2, g["y"][c] - h / 2), h, h,
                                                      fc=AGENT["hotspot"] + "40", ec="none", zorder=2))
        # outlines drawn above the agents so the hot spots stay visible
        from matplotlib.collections import PatchCollection
        self.hs_outline = PatchCollection(
            [matplotlib.patches.Rectangle((g["x"][c] - h / 2, g["y"][c] - h / 2), h, h) for c in w.hotspots],
            facecolor="none", edgecolor=AGENT["hotspot"], linewidth=2.2, zorder=6.8, animated=True)
        ax.add_collection(self.hs_outline)
        for name, rings in zip(w.beat_names, w.beat_rings):
            for r in rings:
                ax.plot(r[:, 0], r[:, 1], color="#a1a1aa", lw=0.7, zorder=2)
            c = np.vstack(rings).mean(0)
            ax.text(c[0], c[1], name, color="#78716c", fontsize=8, ha="center", va="center",
                    zorder=2, alpha=0.8, fontweight="bold")
        for r in w.rings:
            ax.plot(r[:, 0], r[:, 1], color="#1c1917", lw=1.6, zorder=2)
        ext = [g["x0"], g["x0"] + g["ncol"] * h, g["y0"], g["y0"] + g["nrow"] * h]
        self.guard_img = ax.imshow(np.full((g["nrow"], g["ncol"]), np.nan), origin="lower", extent=ext,
                                   cmap=LinearSegmentedColormap.from_list("g", [AGENT["guard"]] * 2),
                                   vmin=0, vmax=1, alpha=0.22, interpolation="nearest", zorder=3,
                                   animated=True)
        e = np.zeros((0, 2))
        self.sc_old = ax.scatter(e[:, 0], e[:, 1], s=60, marker="*", c=AGENT["rob_old"], edgecolors="white",
                                 lw=0.5, zorder=7.5, animated=True)
        self.sc_cit = ax.scatter(e[:, 0], e[:, 1], s=3, c=AGENT["citizen"], lw=0, zorder=4, animated=True)
        self.sc_off = ax.scatter(e[:, 0], e[:, 1], s=9, c=AGENT["waiting"], lw=0, zorder=5, animated=True)
        self.sc_mot = ax.scatter(e[:, 0], e[:, 1], s=16, c=AGENT["motivated"], lw=0, zorder=6, animated=True)
        self.sc_pol = ax.scatter(e[:, 0], e[:, 1], s=36, marker="s", c=AGENT["police"], edgecolors="white",
                                 lw=0.7, zorder=7, animated=True)
        self.sc_hsp = ax.scatter(e[:, 0], e[:, 1], s=50, marker="^", c=AGENT["hs_police"], edgecolors="white",
                                 lw=0.7, zorder=7, animated=True)
        self.rob_lines = LineCollection([], colors=AGENT["rob_line"], linewidths=1.6, zorder=8, animated=True)
        ax.add_collection(self.rob_lines)
        self.sc_rob = ax.scatter(e[:, 0], e[:, 1], s=220, marker="*", c=AGENT["rob_new"], edgecolors="#1c1917",
                                 lw=0.9, zorder=9, animated=True)
        self.title = ax.text(0.0, 1.012, "", transform=ax.transAxes, ha="left", va="bottom",
                             fontsize=11, fontweight="bold", color=T["text"], animated=True)
        self.banner = ax.text(1.0, 1.012, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                              fontweight="bold", color="white", animated=True,
                              bbox=dict(boxstyle="round,pad=0.35", fc=T["danger"], ec="none"))
        self.animated = [self.guard_img, self.sc_old, self.sc_cit, self.sc_off, self.sc_mot, self.hs_outline, self.sc_pol,
                         self.sc_hsp, self.rob_lines, self.sc_rob, self.title, self.banner]
        self.bg = None
        self.canvas.draw()

    def _setup_side(self):
        fig = self.side.fig
        fig.clear()
        ax2, ax3 = fig.subplots(2, 1, height_ratios=[3, 2])
        self.ax2, self.ax3 = ax2, ax3
        days = self.sim.days
        ax2.set_title("Robberies so far")
        if self.obs["complete"]:
            ax2.plot(np.arange(1, days + 1), np.cumsum(self.obs["daily"]), color=COLORS["Observed"],
                     lw=1.2, ls="--", label="observed")
        self.cum_line, = ax2.plot([], [], color=COLORS["ABM"], lw=2, label="this run")
        ax2.set_xlim(0, days)
        ax2.set_xlabel("day of the year")
        ax2.legend(loc="upper left")
        ax3.set_title("Last hour")
        self.bars = ax3.barh(["alone in cell", "officer nearby", "score too low", "robbery"],
                             [0, 0, 0, 0], color=["#cbd5e1", AGENT["police"], AGENT["waiting"],
                                                  AGENT["motivated"]], height=0.6)
        ax3.grid(axis="y", visible=False)
        self.side.draw()

    def _on_draw(self, event):
        if not self.animated or self.sim is None:
            return
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)
        for a in self.animated:
            self.ax.draw_artist(a)

    # ------------------------------------------------------------ positions
    def _citizen_xy(self, out, cur):
        cell = np.where(out, cur, self.sim.home)
        return self.cxy[cell] + self.off

    def _prepare_move(self, prev_xy):
        sim, s = self.sim, self.sim.snapshot
        new_xy = self._citizen_xy(sim.out, sim.cur)
        shown = sim.out.copy()
        if prev_xy is None:
            prev_xy = new_xy
        else:
            shown |= self.prev_out                       # people walking home are still drawn
        idx = np.flatnonzero(shown)
        t = s["t"] + sim.dt
        mot = sim.is_off & (sim.motivated_at <= t) & sim.out
        kind = np.where(mot[idx], 2, np.where(sim.is_off[idx], 1, 0))
        pol_new = (self.cxy[s["rand_pos"]] if s["rand_pos"].size else np.zeros((0, 2)),
                   self.cxy[s["hs_pos"]] if s["hs_pos"].size else np.zeros((0, 2)))
        pol_old = [old if len(old) == len(new) else new for old, new in zip(self.prev_pol, pol_new)]
        self.anim = dict(idx=idx, a=prev_xy[idx], b=new_xy[idx], kind=kind, pol_a=pol_old, pol_b=pol_new)
        self.prev_pol = pol_new
        self.prev_out = sim.out.copy()
        self.prev_xy = new_xy
        g = self.w.grid
        img = np.full((g["nrow"], g["ncol"]), np.nan)
        img[g["row"][s["guard"]], g["col"][s["guard"]]] = 1
        self.guard = img
        # robberies: the last 24 h are drawn large; older ones move to the persistent layer
        self.recent += self.tick_robs
        keep = sim.step_no - self.RECENT_TICKS
        aged = [r for r in self.recent if r[0] <= keep]
        if aged:
            self.old_xy = np.vstack([self.old_xy, np.array([r[2] for r in aged])])
        self.recent = [r for r in self.recent if r[0] > keep]

    def _draw_frame(self, alpha):
        if self.anim is None:
            return
        an = self.anim
        xy = an["a"] + (an["b"] - an["a"]) * alpha
        k = an["kind"]
        none = np.zeros((0, 2))
        self.sc_cit.set_offsets(xy[k == 0] if self.show_cit.get() else none)
        self.sc_off.set_offsets(xy[k == 1])
        self.sc_mot.set_offsets(xy[k == 2])
        for sc, a, b in zip((self.sc_pol, self.sc_hsp), an["pol_a"], an["pol_b"]):
            sc.set_offsets(a + (b - a) * alpha if len(b) else none)
        self.guard_img.set_data(self.guard if self.show_guard.get() else np.full_like(self.guard, np.nan))
        self.sc_old.set_offsets(self.old_xy if (self.show_old.get() and len(self.old_xy)) else none)
        if self.recent:
            self.rob_lines.set_segments([np.array([r[1], r[2]]) for r in self.recent])
            self.sc_rob.set_offsets(np.array([r[2] for r in self.recent]))
        else:
            self.rob_lines.set_segments([])
            self.sc_rob.set_offsets(none)
        s = self.sim.snapshot
        self.title.set_text(self._when(s))
        self.banner.set_visible(self.sim.step_no <= self.banner_until)
        if self.bg is None:
            self.canvas.draw()
            return
        self.canvas.restore_region(self.bg)
        for a in self.animated:
            self.ax.draw_artist(a)
        self.canvas.blit(self.fig.bbox)

    def _redraw(self):
        if self.anim is not None and self.sim is not None:
            self._draw_frame(1.0)

    def _when(self, s, short=False):
        hh = s["hour"] + self.sim.dt
        clock = f"{int(hh) % 24:02d}:{int(round((hh % 1) * 60)) % 60:02d}"
        if s["day"] < 0:
            return f"Day {s['day']} {clock}" if short else f"Burn-in day {s['day']}, {clock}"
        d = self.w.day_date(s["day"])
        if short:
            return d.strftime("%d %b ") + clock
        watch = ("day", "evening", "early-morning")[s["watch"]]
        return d.strftime("%a %d %b %Y  ") + clock + f"   ({watch} watch)"

    def _update_side(self, force=False):
        s, sim = self.sim.snapshot, self.sim
        n_mot = int(s["motivated"].sum())
        n_rob = int(s["rob_cells"].size)
        alone = n_mot - s["n_policed"] - s["n_score"] - n_rob
        for bar, v in zip(self.bars, [alone, s["n_policed"], s["n_score"], n_rob]):
            bar.set_width(v)
        self.ax3.set_xlim(0, max(10, n_mot))
        now = time.time()
        if self.cum_days and (force or now - getattr(self, "_side_t", 0) > 0.4 or self.sim.done):
            self.cum_line.set_data(self.cum_days, self.cum_rob)
            top = max(self.ax2.get_ylim()[1], self.cum_rob[-1] * 1.1, 1)
            self.ax2.set_ylim(0, top)
            self._side_t = now
            self.side.draw()
        elif force:
            self.side.draw()
        day = s["day"]
        total = int(sim.rec["robberies"].sum())
        self.v_time.set(self._when(s, short=True))
        self.v_rob.set(f"{total:,}" if day >= 0 else "burn-in")
        if self.obs["complete"] and day >= 0:
            self.v_obs.set(f"{int(self.obs['daily'][: day + 1].sum()):,}")
        else:
            self.v_obs.set("-")
        self.v_mot.set(f"{n_mot:,}")
        self.v_pol.set(f"{s['officers']} / {s['hs_pos'].size}")

    # ------------------------------------------------------------ running
    def _advance(self):
        sim = self.sim
        n = self.SPEEDS[self.speed.get()][1]
        prev_xy = self.prev_xy
        self.tick_robs = []
        feed_rows = []
        for _ in range(n):
            if sim.done:
                break
            sim.step(keep_snapshot=True)
            s = sim.snapshot
            if s["rob_cells"].size:
                oxy = self.cxy[s["rob_cells"]] + self.off[s["rob_off"]]
                vxy = self.cxy[s["rob_cells"]] + self.off[s["rob_victims"]]
                when = self._when(s, short=True)
                for c, o, ox, vx in zip(s["rob_cells"], s["rob_off"], oxy, vxy):
                    self.tick_robs.append([sim.step_no, ox, vx])
                    beat = self.w.beat_names[self.w.beat[c]]
                    people = int(np.count_nonzero(s["where"] == c))
                    feed_rows.append((when, beat, "chronic" if sim.chronic[o] else "other", people))
                self.banner.set_text(f"Robbery in beat {feed_rows[-1][1]} at {when[-5:]}")
                self.banner_until = sim.step_no + max(2, n)
            if s["day"] >= 0 and sim.step_no % sim.ticks_per_day == 0:
                self.cum_days.append(s["day"] + 1)
                self.cum_rob.append(sim.rec["robberies"][: s["day"] + 1].sum())
        for row in feed_rows:
            self.feed.insert("", 0, values=row)
        extra = self.feed.get_children()[300:]
        if extra:
            self.feed.delete(*extra)
        self._prepare_move(prev_xy)
        self._update_side()

    def toggle(self):
        if not self.active():
            return
        self.running = not self.running
        self.pause_btn.configure(text="Pause" if self.running else "Resume")
        self.step_btn.configure(state="disabled" if self.running else "normal")
        self.app.status.set("ABM running (run 1, shown live)" if self.running else "ABM paused")
        if self.running:
            self.frame = 0
            self.after(10, self.loop)

    def step_once(self):
        if self.active() and not self.running:
            self._advance()
            self._draw_frame(1.0)
            if self.sim.done:
                self._finish()

    def loop(self):
        if not self.running or self.sim is None:
            return
        _, _, nf, d = self.SPEEDS[self.speed.get()]
        if self.frame == 0:
            if self.sim.done:
                self._finish()
                return
            self._advance()
        self.frame += 1
        self._draw_frame(min(1.0, self.frame / nf))
        if self.frame >= nf:
            self.frame = 0
        self.app._progress(self.sim.step_no / self.sim.total_ticks, direct=True)
        self.after(d, self.loop)

    def _buttons_idle(self):
        self.pause_btn.configure(text="Pause", state="disabled")
        self.step_btn.configure(state="disabled")

    def _finish(self):
        self.running = False
        self._buttons_idle()
        res = self.sim.result()
        cb, self.on_done = self.on_done, None
        if cb:
            cb(res)


# ---------------------------------------------------------------- live SD view
class SDLiveTab(ttk.Frame):
    """Graphs of the SD model drawn while it is solved."""

    PACE = {"Slow (about 10 s)": 10.0, "Normal (about 4 s)": 4.0, "Off (instant)": 0.0}

    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        bar = card(self, padding=(10, 8), fill="x", pady=(8, 8))
        ttk.Label(bar, text="Animation", style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
        self.pace = tk.StringVar(value="Normal (about 4 s)")
        ttk.Combobox(bar, textvariable=self.pace, values=list(self.PACE), state="readonly",
                     width=20).pack(side="left")
        ttk.Label(bar, text="The SD model solves the same rules as expected values. The animation only "
                            "slows the drawing; the result is the same.", style="CardMuted.TLabel").pack(
            side="left", padx=12)
        stats = ttk.Frame(self)
        stats.pack(fill="x", pady=(0, 8))
        self.v_day = stat(stats, "Day")
        self.v_rob = stat(stats, "Robberies so far")
        self.v_obs = stat(stats, "Observed by this day")
        self.v_mot = stat(stats, "Motivated offenders")
        self.v_jail = stat(stats, "Removed after arrest")
        self.plot = PlotTab(self, (9, 5.6))
        self.plot.pack(fill="both", expand=True)
        self.plot.placeholder("Press  Run SD  to watch the system dynamics model as it is solved")
        self.dirty = False
        self.playing = False

    def pace_seconds(self):
        return self.PACE.get(self.pace.get(), 4.0)

    def reset(self, p):
        q = PRM.full(p)
        w = get_world(q, self.app.log, assign=False)
        self.days, self.burn = q["sim_days"], q["burn_in_days"]
        self.obs = w.observed(self.days)
        self.t, self.y = [], []
        fig = self.plot.fig
        fig.clear()
        axs = fig.subplots(2, 2)
        (a1, a2), (a3, a4) = axs
        self.axs = axs
        for ax in axs.ravel():
            ax.set_xlim(-self.burn, self.days)
            ax.axvspan(-self.burn, 0, color="#f1f5f9", zorder=0)
            ax.set_xlabel("day (shaded: burn-in, not counted)")
        x = np.arange(1, self.days + 1)
        a1.set_title("Robberies so far")
        if self.obs["complete"]:
            a1.plot(x, np.cumsum(self.obs["daily"]), color=COLORS["Observed"], ls="--", lw=1.2, label="observed")
            a2.plot(x - 0.5, np.convolve(self.obs["daily"], np.ones(7) / 7, mode="same"),
                    color=COLORS["Observed"], lw=1, alpha=0.7, label="observed (7-day mean)")
        self.l_cum, = a1.plot([], [], color=COLORS["SD"], lw=2.2, label="SD model")
        a1.legend(loc="upper left")
        a2.set_title("Robberies per day")
        self.l_rate, = a2.plot([], [], color=COLORS["SD"], lw=1.8, label="SD model")
        a2.legend(loc="upper left")
        a3.set_title("Offenders (stocks)")
        self.l_U, = a3.plot([], [], color=AGENT["waiting"], lw=2, label="waiting")
        self.l_M, = a3.plot([], [], color=AGENT["motivated"], lw=2, label="motivated")
        a3.legend(loc="center right")
        a4.set_title("Removed after arrest, and fear")
        self.l_J, = a4.plot([], [], color="#0d9488", lw=2, label="removed after arrest")
        a4.set_ylabel("offenders removed", color="#0d9488")
        self.a4b = a4.twinx()
        self.a4b.spines["right"].set_visible(True)
        self.a4b.grid(False)
        self.l_F, = self.a4b.plot([], [], color="#7c3aed", lw=1.6, ls="--", label="fear index (0-1)")
        self.a4b.set_ylabel("fear index", color="#7c3aed")
        self.a4b.set_ylim(0, 1)
        a4.legend(handles=[self.l_J, self.l_F], loc="upper left")
        self.plot.draw()
        self.dirty = False

    def play(self, t, y, seconds, done):
        """Replay a solved run over about `seconds` of wall-clock time, then call done()."""
        self.T, self.Y = list(t), list(y)
        self.playing, self.done_cb, self.t0 = True, done, time.time()
        self.seconds = seconds
        self._tick()

    def _tick(self):
        if not self.playing:
            return
        n = len(self.T)
        frac = (time.time() - self.t0) / self.seconds if self.seconds > 0 else 1.0
        k = n if frac >= 1 else max(1, int(frac * n))
        self.t, self.y = self.T[:k], self.Y[:k]
        self.dirty = True
        self.refresh(force=True)
        if k < n:
            self.after(60, self._tick)
        else:
            self.playing = False
            cb, self.done_cb = self.done_cb, None
            if cb:
                cb()

    def stop(self):
        self.playing = False
        self.done_cb = None

    def add(self, t, y):
        self.t.append(t)
        self.y.append(y)
        self.dirty = True

    def refresh(self, force=False):
        if not self.dirty or not self.t:
            return
        now = time.time()
        if not force and now - getattr(self, "_last", 0) < 0.25:
            return
        self._last = now
        self.dirty = False
        t = np.array(self.t)
        y = np.array(self.y)
        i0 = np.searchsorted(t, 0.0)
        base = np.interp(0.0, t, y[:, 7]) if t[-1] >= 0 else 0.0
        post = t >= 0
        self.l_cum.set_data(t[post], y[post, 7] - base)
        if len(t) > 1:
            rate = np.diff(y[:, 7]) / np.maximum(np.diff(t), 1e-9)
            self.l_rate.set_data(t[1:], rate)
        self.l_U.set_data(t, y[:, 0] + y[:, 1])
        self.l_M.set_data(t, y[:, 2] + y[:, 3])
        self.l_J.set_data(t, y[:, 4] + y[:, 5])
        self.l_F.set_data(t, y[:, 6])
        for ax in self.axs.ravel():
            top = 1.0
            for ln in ax.get_lines():
                yd = np.asarray(ln.get_ydata(), float)
                if yd.size:
                    top = max(top, np.nanmax(yd))
            ax.set_ylim(0, top * 1.08)
        self.plot.draw()
        day = int(np.floor(t[-1]))
        rob = (y[-1, 7] - base) if t[-1] >= 0 else 0
        self.v_day.set(f"{day}" if day >= 0 else f"burn-in {day}")
        self.v_rob.set(f"{rob:,.0f}")
        if self.obs["complete"] and day >= 0:
            self.v_obs.set(f"{int(self.obs['daily'][: min(day, self.days - 1) + 1].sum()):,}")
        else:
            self.v_obs.set("-")
        self.v_mot.set(f"{y[-1, 2] + y[-1, 3]:,.0f}")
        self.v_jail.set(f"{y[-1, 4] + y[-1, 5]:,.1f}")
        _ = i0


# ---------------------------------------------------------------- the app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hot spots policing simulator - Chicago Police District 11")
        self.geometry("1540x940")
        self.minsize(1100, 700)
        apply_theme(self)
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.history = []            # list of dicts: id, model, label, params, result
        self.vars = {}
        self.labels = {}
        self.pending = []            # models still to run after the current one (Run both)
        self.batch_ids = []
        self._build()
        self.after(50, self._poll)
        self.log("Ready. Hover over any input (or its i) for its meaning and source. "
                 "The first run reads the crime data and builds the grid (a few seconds).")

    # ------------------------------------------------------------ layout
    def _build(self):
        self._build_menu()
        head = ttk.Frame(self, style="Header.TFrame", padding=(18, 12))
        head.pack(side="top", fill="x")
        titles = ttk.Frame(head, style="Header.TFrame")
        ttk.Label(titles, text="Hot spots policing simulator", style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(titles, text="Chicago Police District 11 (Harrison)  ·  robbery  ·  "
                               "agent-based model and system dynamics", style="HeaderSub.TLabel").pack(anchor="w")
        btns = ttk.Frame(head, style="Header.TFrame")
        btns.pack(side="right")
        scen = ttk.Frame(head, style="Header.TFrame")
        scen.pack(side="right", padx=(0, 18))
        ttk.Label(scen, text="PATROL SCENARIO", style="HeaderSub.TLabel", font=(FONT, 8, "bold")).pack(anchor="w")
        self.scenario = tk.StringVar(value="Random patrol")
        cb = ttk.Combobox(scen, textvariable=self.scenario, values=list(SCENARIOS) + ["Custom"],
                          state="readonly", width=26)
        cb.pack(anchor="w")
        cb.bind("<<ComboboxSelected>>", lambda e: self.apply_scenario())
        Tooltip(cb, SCENARIO_HELP)
        titles.pack(side="left", fill="x", expand=True)
        self.run_btns = []
        for text, models, style in (("Run ABM", ["ABM"], "HeaderAccent.TButton"),
                                    ("Run SD", ["SD"], "HeaderAccent.TButton"),
                                    ("Run both", ["SD", "ABM"], "Header.TButton")):
            b = ttk.Button(btns, text=text, style=style, command=lambda m=models: self.run_models(m))
            b.pack(side="left", padx=4)
            self.run_btns.append(b)
        self.stop_btn = ttk.Button(btns, text="Stop", style="HeaderDanger.TButton", command=self.stop,
                                   state="disabled")
        self.stop_btn.pack(side="left", padx=(12, 0))
        tips = {"Run ABM": "Plays run 1 on the map (ABM live tab), runs any other runs in the background, "
                           "then logs the average in Runs.",
                "Run SD": "Solves the SD model with live graphs (SD live tab) and logs the run in Runs.",
                "Run both": "SD first, then the ABM, with the same inputs."}
        for b in self.run_btns:
            Tooltip(b, tips[b.cget("text")])

        status = ttk.Frame(self, style="Card.TFrame", padding=(14, 5))
        status.pack(side="bottom", fill="x")
        self.status = tk.StringVar(value="Ready")
        ttk.Label(status, textvariable=self.status, style="Status.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(status, length=280, maximum=1.0, style="Horizontal.TProgressbar")
        self.progress.pack(side="right", pady=3)

        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=12, pady=(10, 8))
        side = ttk.Frame(main)
        content = ttk.Frame(main)
        main.add(side, weight=0)
        main.add(content, weight=1)
        self._build_inputs(side)

        right = ttk.Notebook(content)
        right.pack(fill="both", expand=True, padx=(10, 0))
        self.right = right
        self.live_tab = LiveTab(right, self)
        self.sd_tab = SDLiveTab(right, self)
        self.ts_tab = ttk.Frame(right)
        self.map_tab = PlotTab(right)
        self.hist_tab = ttk.Frame(right)
        self.exp_tab = ttk.Frame(right)
        log_tab = ttk.Frame(right)
        for frame, text in ((self.live_tab, "ABM live"), (self.sd_tab, "SD live"), (self.ts_tab, "Results"),
                            (self.map_tab, "Maps"), (self.hist_tab, "Runs"), (self.exp_tab, "Experiments"),
                            (log_tab, "Log")):
            right.add(frame, text=text)
        self._build_results(self.ts_tab)
        self.map_tab.placeholder("Maps of observed and simulated robberies appear here after a run")
        self._build_history(self.hist_tab)
        self._build_experiments(self.exp_tab)
        box = card(log_tab, padding=0, fill="both", expand=True, pady=(8, 0))
        self.logbox = text_box(box)
        self.logbox.configure(highlightthickness=0)
        self.logbox.pack(fill="both", expand=True)

    def _build_menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Save inputs...", command=self.save_params, accelerator="Ctrl+S")
        f.add_command(label="Load inputs...", command=self.load_params, accelerator="Ctrl+O")
        f.add_command(label="Reset inputs to defaults", command=self.reset_params)
        f.add_separator()
        f.add_command(label="Export results...", command=self.export, accelerator="Ctrl+E")
        f.add_separator()
        f.add_command(label="Quit", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        r = tk.Menu(m, tearoff=0)
        r.add_command(label="Run ABM", command=lambda: self.run_models(["ABM"]), accelerator="F5")
        r.add_command(label="Run SD", command=lambda: self.run_models(["SD"]), accelerator="F6")
        r.add_command(label="Run both", command=lambda: self.run_models(["SD", "ABM"]))
        r.add_command(label="Stop", command=self.stop, accelerator="Esc")
        m.add_cascade(label="Run", menu=r)
        e = tk.Menu(m, tearoff=0)
        for i, name in enumerate(("Calibrate threshold", "Weisburd conditions", "Parameter sweep",
                                  "SD step size")):
            e.add_command(label=name + "...", command=lambda i=i: self.open_experiment(i))
        m.add_cascade(label="Experiments", menu=e)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="How to use", command=self.show_help)
        m.add_cascade(label="Help", menu=h)
        self.configure(menu=m)
        self.bind("<Control-s>", lambda e: self.save_params())
        self.bind("<Control-o>", lambda e: self.load_params())
        self.bind("<Control-e>", lambda e: self.export())
        self.bind("<F5>", lambda e: self.run_models(["ABM"]))
        self.bind("<F6>", lambda e: self.run_models(["SD"]))
        self.bind("<Escape>", lambda e: self.stop())

    def show_help(self):
        messagebox.showinfo("How to use", (
            "1. Set inputs on the left. Hover over a name or its i for its meaning, default and source. "
            "Changed inputs turn blue.\n\n"
            "2. Run ABM plays the agent-based model on the District 11 map (ABM live). Pause, step or "
            "change the speed there. Every robbery stays on the map and is listed in the feed.\n\n"
            "3. Run SD solves the system dynamics model and draws its graphs as it goes (SD live).\n\n"
            "4. Every finished run is logged in Runs, with its graphs in Results and Maps. Select several "
            "runs to compare them.\n\n"
            "5. Experiments has calibration, the Weisburd conditions, parameter sweeps and the SD "
            "step-size study.\n\nFile > Save inputs keeps a set of inputs; File > Export writes all results "
            "to the outputs folder."))

    def _build_inputs(self, side):
        head = ttk.Frame(side)
        head.pack(fill="x", pady=(0, 4))
        ttk.Label(head, text="Model inputs", style="Section.TLabel").pack(side="left")
        ttk.Button(head, text="Reset", command=self.reset_params).pack(side="right")
        ttk.Label(side, text="Hover over an input for its meaning and source. Changed inputs turn blue.",
                  style="Muted.TLabel", wraplength=420, justify="left").pack(anchor="w", pady=(0, 6))
        nb = ttk.Notebook(side)
        nb.pack(fill="both", expand=True)
        tabs = {"shared": "Both models", "abm": "ABM only", "sd": "SD only", "fixed": "Fixed"}
        frames = {}
        for scope, title in tabs.items():
            sf = ScrollFrame(nb)
            nb.add(sf, text=title)
            frames[scope] = sf.inner
        fx = card(frames["fixed"], fill="x", pady=(6, 6))
        ttk.Label(fx, text="Fixed constants of the study design", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        for i, (k, v) in enumerate(PRM.FIXED_LABELS, start=1):
            ttk.Label(fx, text=k, style="CardMuted.TLabel").grid(row=i, column=0, sticky="nw", pady=2)
            ttk.Label(fx, text=v, style="Card.TLabel", wraplength=250).grid(row=i, column=1, sticky="w",
                                                                           padx=(10, 0), pady=2)
        ttk.Label(frames["fixed"], text="These are not inputs: both models always use them.",
                  style="Muted.TLabel", wraplength=400).pack(anchor="w", padx=4)
        groups = {}
        for prm in PRM.PARAMS:
            key = (prm.scope, prm.group)
            if key not in groups:
                box = card(frames[prm.scope], padding=(12, 10), fill="x", pady=(6, 4))
                ttk.Label(box, text=prm.group, style="CardTitle.TLabel").grid(row=0, column=0, columnspan=4,
                                                                             sticky="w", pady=(0, 6))
                box.columnconfigure(0, weight=1)
                groups[key] = [box, 1]
            box, row = groups[key]
            tip = prm.help + (f"\n\nDefault: {prm.default}" + (f" {prm.unit}" if prm.unit else ""))
            lab = ttk.Label(box, text=prm.label, style="Card.TLabel", wraplength=190, justify="left")
            lab.grid(row=row, column=0, sticky="w", pady=3)
            info = ttk.Label(box, text="ⓘ", style="Info.TLabel", cursor="question_arrow")
            info.grid(row=row, column=1, sticky="w", padx=(2, 8))
            if prm.kind == "bool":
                var = tk.BooleanVar(value=prm.default)
                w = ttk.Checkbutton(box, variable=var)
            elif prm.kind == "choice":
                var = tk.StringVar(value=str(prm.default))
                w = ttk.Combobox(box, textvariable=var, values=[str(c) for c in prm.choices], state="readonly",
                                 width=min(16, max(6, max(len(str(c)) for c in prm.choices))))
            else:
                var = tk.StringVar(value=str(prm.default))
                w = ttk.Entry(box, textvariable=var, width=9, justify="right")
            w.grid(row=row, column=2, sticky="e")
            ttk.Label(box, text=prm.unit, style="CardMuted.TLabel", width=8).grid(row=row, column=3, sticky="w",
                                                                                padx=(6, 0))
            for widget in (lab, info, w):
                Tooltip(widget, tip)
            var.trace_add("write", lambda *_, k=prm.key: self._mark(k))
            if prm.key in ("patrol_share", "hs_officer_share", "hs_time_share"):
                var.trace_add("write", lambda *_: self._sync_scenario())
            self.vars[prm.key] = var
            self.labels[prm.key] = lab
            groups[key][1] += 1

    def apply_scenario(self):
        name = self.scenario.get()
        if name not in SCENARIOS:
            return
        d = PRM.defaults()
        vals = dict(SCENARIOS[name])
        if name != "No police":
            try:
                cur = PRM.coerce("patrol_share", self.vars["patrol_share"].get())
            except Exception:
                cur = 0
            vals["patrol_share"] = cur if cur > 0 else d["patrol_share"]
        vals.setdefault("hs_time_share", PRM.coerce("hs_time_share", self.vars["hs_time_share"].get())
                        if name == "No police" else d["hs_time_share"])
        self._setting_scenario = True
        self.set_params({k: (round(v, 4) if isinstance(v, float) else v) for k, v in vals.items()})
        self._setting_scenario = False
        self._sync_scenario()
        self.log(f"Patrol scenario: {name}.")

    def _sync_scenario(self):
        if getattr(self, "_setting_scenario", False) or not hasattr(self, "scenario"):
            return
        p = {}
        for k in ("patrol_share", "hs_officer_share", "hs_time_share"):
            try:
                p[k] = PRM.coerce(k, self.vars[k].get())
            except Exception:
                return
        self.scenario.set(scenario_of(p))

    def _mark(self, key):
        prm = PRM.BY_KEY[key]
        try:
            changed = PRM.coerce(key, self.vars[key].get()) != prm.default
            self.labels[key].configure(style="Changed.TLabel" if changed else "Card.TLabel")
        except Exception:
            self.labels[key].configure(style="Error.TLabel")

    def _build_results(self, frame):
        page_intro(frame, "Results of the selected runs", (
            "Top left: robberies per day (7-day mean) against the observed count. Top right: robberies by "
            "zone over the whole period (hot spots, the 330 ft and 660 ft buffers, rest of district; dots = "
            "observed). Bottom left: motivated offenders (left axis) and offenders removed after arrest "
            "(right axis, only a handful at a time). Bottom right: the fear index and patrol officers on duty."))
        self.ts_plot = PlotTab(frame)
        self.ts_plot.pack(fill="both", expand=True)
        self.ts_plot.placeholder("Run a model, or select runs in Runs, to see their results here")

    def _build_history(self, frame):
        page_intro(frame, "Run history", "Every finished run is logged in the list. Select one run to see all its "
                   "outputs below, or several (Ctrl+click) to compare them side by side with the inputs that differ. "
                   "Drag the divider to resize.")
        split = ttk.PanedWindow(frame, orient="vertical")
        split.pack(fill="both", expand=True)
        top, bottom = ttk.Frame(split), ttk.Frame(split)
        split.add(top, weight=1)
        split.add(bottom, weight=4)
        box = card(top, padding=0, fill="both", expand=True)
        cols = ("id", "model", "label") + SUMMARY_COLS
        tv = ttk.Treeview(box, columns=cols, show="headings", selectmode="extended", height=5)
        sb = ttk.Scrollbar(box, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=40 if c == "id" else (60 if c == "model" else (240 if c == "label" else 100)),
                      anchor="w" if c in ("label", "model") else "e")
        sb.pack(side="right", fill="y")
        tv.pack(fill="both", expand=True)
        tv.tag_configure("odd", background="#f8fafc")
        self.tree = tv
        btns = ttk.Frame(bottom)
        btns.pack(fill="x", pady=8)
        ttk.Label(btns, text="Comparison of the selected runs", style="Section.TLabel").pack(side="left", padx=(0, 16))
        ttk.Button(btns, text="Plot selected", style="Accent.TButton", command=self.plot_selected).pack(side="left")
        ttk.Button(btns, text="Use inputs of selected run", command=self.restore_selected).pack(side="left", padx=6)
        ttk.Button(btns, text="Remove selected", command=self.remove_selected).pack(side="left")
        dbox = card(bottom, padding=0, fill="both", expand=True)
        self.detail = text_box(dbox, height=24)
        self.detail.configure(font=("Consolas", 11), highlightthickness=0, padx=14, pady=10)
        dsb = ttk.Scrollbar(dbox, orient="vertical", command=self.detail.yview)
        self.detail.configure(yscrollcommand=dsb.set)
        dsb.pack(side="right", fill="y")
        self.detail.pack(fill="both", expand=True)
        self.detail.insert("end", "Select runs in the list above to compare them here.")
        tv.bind("<<TreeviewSelect>>", lambda e: self.show_details())

    def _build_experiments(self, frame):
        nb = ttk.Notebook(frame)
        nb.pack(fill="both", expand=True, pady=(6, 0))
        self.exp_nb = nb
        pages = [ttk.Frame(nb, padding=(0, 4)) for _ in range(4)]
        for pg, name in zip(pages, ("Calibration", "Weisburd conditions", "Parameter sweep", "SD step size")):
            nb.add(pg, text=name)
        self.exp_pages = pages

        # calibration
        pg = pages[0]
        page_intro(pg, "Calibrate the victimisation score threshold", (
            "Finds the threshold at which the chosen model reproduces the observed robbery count of the "
            "simulated period. Weisburd et al. (2017) chose their threshold of 20 the same way, to give "
            "realistic robbery rates. The result is copied into the input panel and applies to both models."))
        top = card(pg, padding=(10, 8), fill="x", pady=(0, 8))
        ttk.Label(top, text="Calibrate with", style="Card.TLabel").pack(side="left")
        self.cal_model = tk.StringVar(value="SD")
        ttk.Combobox(top, textvariable=self.cal_model, values=("SD", "ABM"), width=6,
                     state="readonly").pack(side="left", padx=6)
        ttk.Button(top, text="Calibrate threshold", style="Accent.TButton", command=self.calibrate).pack(side="left")
        self.cal_result = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.cal_result, style="Card.TLabel").pack(side="left", padx=12)
        self.cal_plot = PlotTab(pg, (9, 4))
        self.cal_plot.pack(fill="both", expand=True)
        self.cal_plot.placeholder("Thresholds tried and the robberies they give appear here")

        # Weisburd conditions
        pg = pages[1]
        page_intro(pg, "Weisburd conditions", (
            "Runs the four conditions of Weisburd et al. (2017) on top of the current inputs: no police, "
            "random patrol, low intensity (1/3 of officers, half their time at hot spots) and high intensity "
            "(1/2 of officers, all their time). Changes are against random patrol."))
        top = card(pg, padding=(10, 8), fill="x", pady=(0, 8))
        self.cond_models = {m: tk.BooleanVar(value=True) for m in ("ABM", "SD")}
        for m, v in self.cond_models.items():
            ttk.Checkbutton(top, text=m, variable=v).pack(side="left", padx=(0, 10))
        ttk.Button(top, text="Run conditions", style="Accent.TButton", command=self.run_conditions).pack(side="left")
        cols = ("model", "condition", "robberies", "change vs random %", "hot spots",
                "hot spots change %", "inner buffer", "inner change %", "outer buffer",
                "outer change %", "rest of district", "rest change %")
        box = card(pg, padding=0, fill="x")
        self.cond_tree = ttk.Treeview(box, columns=cols, show="headings", height=8)
        for c in cols:
            self.cond_tree.heading(c, text=c)
            self.cond_tree.column(c, width=95, anchor="e")
        self.cond_tree.pack(fill="x")
        self.cond_plot = PlotTab(pg, (9, 3.6))
        self.cond_plot.pack(fill="both", expand=True, pady=(8, 0))

        # sweep
        pg = pages[2]
        page_intro(pg, "Parameter sweep", "Runs a list of values of any numeric input and plots an output "
                   "against it. Every run is also logged in Runs.")
        top = card(pg, padding=(10, 8), fill="x", pady=(0, 8))
        numeric = {f"{p.label} ({p.key})": p.key for p in PRM.PARAMS if p.kind in ("float", "int")}
        self.sw_map = numeric
        ttk.Label(top, text="Input", style="Card.TLabel").pack(side="left")
        default = next(k for k, v in numeric.items() if v == "hs_officer_share")
        self.sw_key = tk.StringVar(value=default)
        ttk.Combobox(top, textvariable=self.sw_key, values=list(numeric), width=40,
                     state="readonly").pack(side="left", padx=6)
        ttk.Label(top, text="Values", style="Card.TLabel").pack(side="left", padx=(8, 0))
        self.sw_vals = tk.StringVar(value="0, 0.1, 0.2, 0.33, 0.5")
        ttk.Entry(top, textvariable=self.sw_vals, width=24).pack(side="left", padx=6)
        ttk.Label(top, text="Output", style="Card.TLabel").pack(side="left", padx=(8, 0))
        self.sw_out = tk.StringVar(value="robberies")
        outs = ("robberies", "hot spots", "inner buffer", "outer buffer", "rest of district",
                "arrests", "per 100k residents per year", "share on top 5% cells", "mean fear")
        ttk.Combobox(top, textvariable=self.sw_out, values=outs, width=20,
                     state="readonly").pack(side="left", padx=6)
        self.sw_models = {m: tk.BooleanVar(value=(m == "SD")) for m in ("ABM", "SD")}
        for m, v in self.sw_models.items():
            ttk.Checkbutton(top, text=m, variable=v).pack(side="left", padx=(4, 0))
        ttk.Button(top, text="Run sweep", style="Accent.TButton", command=self.run_sweep).pack(side="left", padx=8)
        self.sw_out.trace_add("write", lambda *_: self._draw_sweep())
        self.sweep_plot = PlotTab(pg)
        self.sweep_plot.pack(fill="both", expand=True)
        self.sweep_result = None

        # step size
        pg = pages[3]
        page_intro(pg, "SD step-size study", "Solves the SD model with Euler and RK2 at several time steps "
                   "and plots the error in total robberies against a reference RK2 run with a 1/16-day step.")
        top = card(pg, padding=(10, 8), fill="x", pady=(0, 8))
        ttk.Button(top, text="Run step-size study", style="Accent.TButton", command=self.step_study).pack(side="left")
        self.step_plot = PlotTab(pg)
        self.step_plot.pack(fill="both", expand=True)

    def open_experiment(self, i):
        self.right.select(self.exp_tab)
        self.exp_nb.select(self.exp_pages[i])

    # ------------------------------------------------------------ inputs
    def read_params(self):
        vals, errors = {}, []
        for k, var in self.vars.items():
            try:
                vals[k] = PRM.coerce(k, var.get())
            except Exception as e:
                errors.append(f"{PRM.BY_KEY[k].label}: {e}")
        if errors:
            messagebox.showerror("Invalid input", "\n".join(errors))
            return None
        return vals

    def set_params(self, vals):
        for k, v in vals.items():
            if k in self.vars:
                self.vars[k].set(v if PRM.BY_KEY[k].kind == "bool" else str(v))

    def save_params(self):
        p = self.read_params()
        if p is None:
            return
        os.makedirs(OUT_DIR, exist_ok=True)
        path = filedialog.asksaveasfilename(initialdir=OUT_DIR, defaultextension=".json",
                                            filetypes=[("Inputs", "*.json")])
        if path:
            PRM.save(p, path)
            self.log(f"Inputs saved to {path}")

    def load_params(self):
        path = filedialog.askopenfilename(initialdir=OUT_DIR, filetypes=[("Inputs", "*.json")])
        if path:
            try:
                self.set_params(PRM.load(path))
                self.log(f"Inputs loaded from {path}")
            except Exception as e:
                messagebox.showerror("Could not load", str(e))

    def reset_params(self):
        self.set_params(PRM.defaults())

    # ------------------------------------------------------------ jobs
    def is_busy(self):
        return (self.live_tab.active() or self.sd_tab.playing or bool(self.worker and self.worker.is_alive())
                or bool(self.pending))

    def busy(self):
        if self.is_busy():
            messagebox.showinfo("Busy", "A run is in progress. Press Stop or wait for it to finish.")
            return True
        return False

    def _set_running(self, on):
        for b in self.run_btns:
            b.configure(state="disabled" if on else "normal")
        self.stop_btn.configure(state="normal" if on else "disabled")
        if not on:
            self.progress["value"] = 0

    def start(self, name, fn, chained=False):
        """Run fn in a worker thread. fn returns a dict; its '_callback' runs in the GUI afterwards."""
        if not chained and self.busy():
            return
        self.stop_event.clear()
        self.status.set(name + "...")
        self.progress["value"] = 0
        self._set_running(True)
        t0 = time.time()

        def job():
            try:
                res = fn()
                self.q.put(("done", name, res, time.time() - t0))
            except InterruptedError:
                self.q.put(("log", f"{name}: stopped."))
                self.q.put(("idle",))
            except Exception:
                self.q.put(("error", traceback.format_exc()))
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def stop(self):
        self.pending = []
        self.stop_event.set()
        if self.live_tab.active():
            self.live_tab.stop()
        if self.sd_tab.playing:
            self.sd_tab.stop()
            self.log("SD: stopped.")
            self._idle("Stopped")

    def log(self, msg):
        self.q.put(("log", msg))

    def _progress(self, f, direct=False):
        if direct:
            self.progress["value"] = f
        else:
            self.q.put(("progress", f))

    def _idle(self, text="Ready"):
        self.pending = []
        self.status.set(text)
        self._set_running(False)

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "log":
                    self.logbox.insert("end", item[1] + "\n")
                    self.logbox.see("end")
                elif kind == "progress":
                    self.progress["value"] = item[1]
                elif kind == "sd":
                    self.sd_tab.add(item[1], item[2])
                elif kind == "cal":
                    self._cal_point(*item[1:])
                elif kind == "idle":
                    self._idle("Stopped")
                elif kind == "error":
                    self._idle("Error - see the Log tab")
                    self.logbox.insert("end", item[1] + "\n")
                    self.logbox.see("end")
                    messagebox.showerror("Error", item[1].strip().splitlines()[-1])
                elif kind == "done":
                    _, name, res, secs = item
                    if self.worker:
                        self.worker.join(timeout=2)
                    self.status.set(f"{name} finished in {secs:.1f} s")
                    self.progress["value"] = 1.0
                    callback = res.pop("_callback", None) if isinstance(res, dict) else None
                    if not self.pending and not name.startswith("Run SD"):
                        self._set_running(False)
                    if callback:
                        callback(res)
        except queue.Empty:
            pass
        self.sd_tab.refresh()
        self.after(40, self._poll)

    # ------------------------------------------------------------ running the models
    def run_models(self, models):
        if self.busy():
            return
        p = self.read_params()
        if p is None:
            return
        self.run_inputs = p
        self.pending = list(models)
        self.batch_ids = []
        self._set_running(True)
        self._next_model()

    def _next_model(self):
        if not self.pending:
            self._idle(self.status.get())
            ids = self.batch_ids
            if ids:
                runs = [h for h in self.history if h["id"] in ids]
                self.tree.selection_set([str(i) for i in ids])
                self.plot_runs(runs)
                self.draw_maps(runs, self.run_inputs)
            return
        m = self.pending.pop(0)
        p = self.run_inputs
        if m == "SD":
            self._run_sd(p)
        else:
            self._run_abm(p)

    def _model_done(self, m, p, res):
        if m == "SD":
            self.sd_tab.refresh(force=True)
        s = res["summary"]
        self.log(f"{m}: {s['robberies']:.1f} robberies (observed in the same period: "
                 f"{s['observed robberies']:.0f})")
        self.batch_ids.append(self._add_history(m, p, res))
        self._next_model()

    def _run_sd(self, p):
        self.right.select(self.sd_tab)
        self.sd_tab.reset(p)
        ts, ys = [], []

        def hook(t, y):
            ts.append(t)
            ys.append(y[:9].copy())

        def fn():
            self.log("Running SD...")
            res = EXP.run_model("SD", p, self._progress, self.stop_event, self.log, on_step=hook)
            # the graphs then replay the solution at the chosen pace
            res["_callback"] = lambda r: self.sd_tab.play(ts, ys, self.sd_tab.pace_seconds(),
                                                          lambda: self._model_done("SD", p, r))
            return res
        self.start("Run SD", fn, chained=True)

    def _run_abm(self, p):
        self.right.select(self.live_tab)
        self.stop_event.clear()
        self._set_running(True)
        self.log("Running ABM: run 1 is shown live in ABM live...")
        reps = p["replications"]

        def after_live(res1):
            if res1 is None:
                self.log("ABM: stopped.")
                self._idle("Stopped")
                return
            if reps == 1:
                w = get_world(PRM.full(p), self.log)
                self._model_done("ABM", p, ABM.combine(w, [res1]))
                return
            self.log(f"ABM: run 1 done ({res1['daily']['robberies'].sum():.0f} robberies); "
                     f"running the other {reps - 1} run(s) in the background...")

            def fn():
                res = EXP.run_model("ABM", p, self._progress, self.stop_event, self.log, first=[res1])
                res["_callback"] = lambda r: self._model_done("ABM", p, r)
                return res
            self.start(f"ABM runs 2 to {reps}", fn, chained=True)
        self.live_tab.begin(p, after_live)

    def _label(self, p):
        d = PRM.defaults()
        police = ("patrol_share", "hs_officer_share", "hs_time_share")
        sc = scenario_of(p)
        diff = [f"{k}={p[k]:.4g}" if isinstance(p[k], float) else f"{k}={p[k]}"
                for k in p if p[k] != d[k] and PRM.BY_KEY[k].scope == "shared" and (sc == "Custom" or k not in police)]
        return f"[{sc}] " + (", ".join(diff) if diff else "defaults")

    def _add_history(self, model, p, res, label=None):
        rid = self.history[-1]["id"] + 1 if self.history else 1
        h = dict(id=rid, model=model, label=label or self._label(p), params=dict(p), result=res)
        self.history.append(h)
        s = res["summary"]
        vals = [rid, model, h["label"]] + [self._fmt(s.get(c)) for c in SUMMARY_COLS]
        self.tree.insert("", "end", iid=str(rid), values=vals, tags=("odd",) if rid % 2 else ())
        return rid

    @staticmethod
    def _fmt(v):
        if v is None:
            return ""
        if isinstance(v, float):
            if np.isnan(v):
                return "n/a"
            return f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"
        return str(v)

    def selected(self):
        ids = {int(i) for i in self.tree.selection()}
        return [h for h in self.history if h["id"] in ids]

    def plot_selected(self):
        sel = self.selected()
        if sel:
            self.plot_runs(sel)
            self.draw_maps(sel, sel[-1]["params"])
            self.right.select(self.ts_tab)

    def restore_selected(self):
        sel = self.selected()
        if sel:
            self.set_params(sel[-1]["params"])
            self.log(f"Inputs of run {sel[-1]['id']} copied to the input panel.")

    def remove_selected(self):
        for h in self.selected():
            self.tree.delete(str(h["id"]))
            self.history.remove(h)

    def show_details(self):
        sel = self.selected()
        d = self.detail
        d.delete("1.0", "end")
        d.tag_configure("h", font=("Consolas", 11, "bold"), foreground=T["accent"])
        d.tag_configure("muted", foreground=T["muted"])
        if not sel:
            d.insert("end", "Select runs in the list above to compare them here.", "muted")
            return
        d.insert("end", "Runs\n", "h")
        for h in sel:
            d.insert("end", f"  run {h['id']:<4}{h['model']:<5}{h['label']}\n")
        if len(sel) > 1:
            keys = [k for k in sel[0]["params"] if len({repr(h["params"][k]) for h in sel}) > 1]
            d.insert("end", "\nInputs that differ\n", "h")
            for k in keys:
                d.insert("end", f"  {PRM.BY_KEY[k].label:<46}" + "".join(
                    f"{str(round(h['params'][k], 4) if isinstance(h['params'][k], float) else h['params'][k]):>16}"
                    for h in sel) + "\n")
            if not keys:
                d.insert("end", "  none: the same inputs, so differences come from the model or the seed\n", "muted")
        names = list(sel[0]["result"]["summary"].keys())
        for h in sel[1:]:
            names += [n for n in h["result"]["summary"] if n not in names]
        two = len(sel) == 2
        head = f"  {'output':<46}" + "".join(f"{('run ' + str(h['id']) + ' ' + h['model']):>16}" for h in sel)
        if two:
            head += f"{'change':>12}"
        d.insert("end", "\nOutputs\n", "h")
        d.insert("end", head + "\n", "muted")
        for n in names:
            vals = [h["result"]["summary"].get(n) for h in sel]
            line = f"  {n:<46}" + "".join(f"{self._fmt(v):>16}" for v in vals)
            if two and all(isinstance(v, (int, float)) for v in vals) and vals[0] and not np.isnan(vals[0]):
                line += f"{100 * (vals[1] / vals[0] - 1):>+11.1f}%"
            d.insert("end", line + "\n")
        if two:
            d.insert("end", "\n  change = second run against the first, in %\n", "muted")

    # ------------------------------------------------------------ plots
    def _run_color(self, runs, i, h):
        same_model = len({r["model"] for r in runs}) == len(runs)
        return COLORS[h["model"]] if same_model else PALETTE[i % len(PALETTE)]

    def plot_runs(self, runs):
        fig = self.ts_plot.fig
        fig.clear()
        axs = fig.subplots(2, 2)
        p = PRM.full(runs[0]["params"])
        w = get_world(p, self.log, assign=False)
        days = p["sim_days"]
        obs = w.observed(days)
        x = np.arange(days)

        def smooth(v, k=7):
            v = np.asarray(v, float)
            return np.convolve(v, np.ones(k) / k, mode="same") if v.size >= k else v
        ax = axs[0, 0]
        if obs["complete"]:
            ax.plot(x, smooth(obs["daily"]), color=COLORS["Observed"], lw=1.4, ls="--", label="observed")
        for i, h in enumerate(runs):
            ax.plot(x[: len(h["result"]["daily"]["robberies"])], smooth(h["result"]["daily"]["robberies"]),
                    color=self._run_color(runs, i, h), label=f"run {h['id']} {h['model']}")
        ax.set_title("Robberies per day (7-day mean)")
        ax.set_xlabel(f"day from {p['start_date']}")
        ax.legend()

        ax = axs[0, 1]
        width = 0.8 / max(len(runs), 1)
        zones = ("hot spots", "inner buffer", "outer buffer", "rest of district")
        for i, h in enumerate(runs):
            s = h["result"]["summary"]
            ax.bar(np.arange(4) + i * width, [s[z] for z in zones], width, color=self._run_color(runs, i, h),
                   label=f"run {h['id']} {h['model']}")
        if obs["complete"]:
            oc = [obs["cells"][w.zone == zi].sum() for zi in range(4)]
            ax.scatter(np.arange(4) + width * (len(runs) - 1) / 2, oc, color="k", zorder=3, label="observed")
        ax.set_xticks(np.arange(4) + width * (len(runs) - 1) / 2,
                      ["hot spots", "inner buffer\n(330 ft)", "outer buffer\n(660 ft)", "rest of\ndistrict"])
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="x", visible=False)
        ax.set_title("Robberies by zone, whole period (log scale)")
        ax.legend()

        ax = axs[1, 0]
        axr = ax.twinx()
        axr.spines["right"].set_visible(True)
        axr.grid(False)
        handles = []
        for i, h in enumerate(runs):
            d = h["result"]["daily"]
            c = self._run_color(runs, i, h)
            l1, = ax.plot(x, d["offenders motivated"], color=c, label=f"run {h['id']} motivated (left)")
            l2, = axr.plot(x, d["offenders jailed"], color=c, ls=":", lw=1.4,
                           label=f"run {h['id']} removed (right)")
            handles += [l1, l2]
        ax.set_ylabel("motivated offenders")
        axr.set_ylabel("offenders removed after arrest")
        axr.set_ylim(bottom=0)
        ax.set_title("Offenders")
        ax.legend(handles=handles, loc="lower right", fontsize=7)

        ax = axs[1, 1]
        axr = ax.twinx()
        axr.spines["right"].set_visible(True)
        axr.grid(False)
        for i, h in enumerate(runs):
            ax.plot(x, h["result"]["daily"]["fear"], color=self._run_color(runs, i, h), label=f"run {h['id']} fear")
        axr.plot(x, runs[0]["result"]["daily"]["officers on patrol"], color="#94a3b8", lw=1.2, ls=":")
        axr.set_ylabel("patrol officers on duty (dotted)", color="#64748b")
        ax.set_ylim(0, 1)
        ax.set_ylabel("fear index (0-1)")
        ax.set_title("Fear and patrol officers")
        ax.legend(loc="upper left")
        self.ts_plot.draw()

    def _map(self, ax, w, values, title):
        g = w.grid
        img = np.full((g["nrow"], g["ncol"]), np.nan)
        img[g["row"], g["col"]] = values
        ext = [g["x0"], g["x0"] + g["ncol"] * g["cell"], g["y0"], g["y0"] + g["nrow"] * g["cell"]]
        im = ax.imshow(img, origin="lower", extent=ext, cmap=HEAT, interpolation="nearest",
                       vmin=0, vmax=max(np.nanpercentile(values, 99.5), 1e-9))
        for rings in w.beat_rings:
            for r in rings:
                ax.plot(r[:, 0], r[:, 1], color="#a1a1aa", lw=0.5)
        for r in w.rings:
            ax.plot(r[:, 0], r[:, 1], color="#1c1917", lw=1)
        hs = w.hotspots
        ax.scatter(g["x"][hs], g["y"][hs], s=18, facecolors="none", edgecolors=T["accent"], lw=0.9)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        return im

    def draw_maps(self, runs, p):
        p = PRM.full(p)
        w = get_world(p, self.log, assign=False)
        fig = self.map_tab.fig
        fig.clear()
        panels = [(w.calib_counts, f"Observed {p['calib_year']} robberies (circles = hot spots)")]
        obs = w.observed(p["sim_days"])
        if obs["complete"]:
            panels.append((obs["cells"], "Observed in the simulated period"))
        for h in runs[-2:]:
            panels.append((h["result"]["cells"], f"Run {h['id']} {h['model']}: simulated"))
        ncol = 2 if len(panels) > 1 else 1
        nrow = int(np.ceil(len(panels) / ncol))
        axs = np.atleast_1d(fig.subplots(nrow, ncol)).ravel()
        for ax, (v, t) in zip(axs, panels):
            im = self._map(ax, w, v, t)
            fig.colorbar(im, ax=ax, shrink=0.8, label="robberies per cell")
        for ax in axs[len(panels):]:
            ax.set_visible(False)
        self.map_tab.draw()

    # ------------------------------------------------------------ calibration
    def calibrate(self):
        p = self.read_params()
        if p is None:
            return
        model = self.cal_model.get()
        self.cal_pts = []
        self.cal_target = None
        self.cal_result.set("Running...")

        def log(msg):
            self.log(msg)
            if "threshold" in msg and "robberies (target" in msg:
                try:
                    th = float(msg.split("threshold")[1].split(":")[0])
                    v = float(msg.split(":")[1].split("robberies")[0])
                    tg = float(msg.split("target")[1].strip(" )"))
                    self.q.put(("cal", th, v, tg))
                except (ValueError, IndexError):
                    pass

        def fn():
            self.log(f"Calibrating the victimisation score threshold with the {model} model...")
            a, v, tgt = EXP.calibrate(model, p, self._progress, self.stop_event, log)
            self.log(f"Calibrated threshold = {a:.4f} ({model} gives {v:.1f}, target {tgt:.0f}). "
                     "It is now in the input panel and applies to both models.")

            def done(_):
                self.vars["threshold"].set(f"{a:.4f}")
                self.cal_result.set(f"Threshold {a:.4f}: {model} gives {v:.0f} robberies (observed {tgt:.0f}). "
                                    "Copied into the inputs.")
            return {"_callback": done}
        self.open_experiment(0)
        self.start(f"Calibrate ({model})", fn)

    def _cal_point(self, th, v, tg):
        self.cal_pts.append((th, v))
        fig = self.cal_plot.fig
        fig.clear()
        ax = fig.subplots()
        pts = sorted(self.cal_pts)
        ax.axhline(tg, color=COLORS["Observed"], ls="--", lw=1.2, label=f"observed ({tg:.0f})")
        ax.plot(*zip(*pts), color=COLORS[self.cal_model.get()], lw=1, alpha=0.5)
        ax.scatter(*zip(*self.cal_pts), color=COLORS[self.cal_model.get()], zorder=3, label="thresholds tried")
        ax.scatter([th], [v], s=90, facecolors="none", edgecolors="k", zorder=4, label="latest")
        ax.set_xlabel("victimisation score threshold")
        ax.set_ylabel("robberies in the simulated period")
        ax.set_title("Calibration search")
        ax.legend()
        self.cal_plot.draw()

    # ------------------------------------------------------------ Weisburd conditions
    def run_conditions(self):
        p = self.read_params()
        if p is None:
            return
        models = [m for m, v in self.cond_models.items() if v.get()]
        if not models:
            return

        def fn():
            res = EXP.conditions(models, p, self._progress, self.stop_event, self.log)
            return {"_callback": lambda r: self._show_conditions(res, p)}
        self.open_experiment(1)
        self.start("Weisburd conditions", fn)

    def _show_conditions(self, res, p):
        self.cond_tree.delete(*self.cond_tree.get_children())
        zones = ("robberies", "hot spots", "inner buffer", "outer buffer", "rest of district")
        models = sorted({m for m, _ in res})
        for m in models:
            base = res[(m, "Random patrol")]["summary"]
            for name in PRM.CONDITIONS:
                s = res[(m, name)]["summary"]
                row = [m, name]
                for z in zones:
                    row += [f"{s[z]:.1f}", f"{100 * (s[z] / base[z] - 1):+.1f}" if base[z] else "n/a"]
                self.cond_tree.insert("", "end", values=row)
                q = dict(p)
                q.update(PRM.CONDITIONS[name])
                self._add_history(m, q, res[(m, name)], label=f"[{name}] " + self._label(p))
        fig = self.cond_plot.fig
        fig.clear()
        axs = np.atleast_1d(fig.subplots(1, 2))
        names = list(PRM.CONDITIONS)
        width = 0.8 / len(models)
        for j, z in enumerate(("robberies", "hot spots")):
            ax = axs[j]
            for i, m in enumerate(models):
                base = res[(m, "Random patrol")]["summary"][z]
                vals = [100 * (res[(m, n)]["summary"][z] / base - 1) if base else 0 for n in names]
                ax.bar(np.arange(len(names)) + i * width, vals, width, label=m, color=COLORS[m])
            ax.axhline(0, color="#334155", lw=0.8)
            ax.set_xticks(np.arange(len(names)) + width * (len(models) - 1) / 2, names)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{'District' if z == 'robberies' else 'Hot spot'} robberies, % change vs random patrol")
            ax.legend()
        self.cond_plot.draw()

    # ------------------------------------------------------------ sweep
    def run_sweep(self):
        p = self.read_params()
        if p is None:
            return
        key = self.sw_map.get(self.sw_key.get(), self.sw_key.get())
        try:
            values = [PRM.coerce(key, v) for v in self.sw_vals.get().split(",") if v.strip()]
        except Exception as e:
            messagebox.showerror("Invalid values", str(e))
            return
        models = [m for m, v in self.sw_models.items() if v.get()]
        if not values or not models:
            return

        def fn():
            res = EXP.sweep(models, p, key, values, self._progress, self.stop_event, self.log)
            return {"_callback": lambda r: self._after_sweep(key, res, p)}
        self.open_experiment(2)
        self.start(f"Sweep {key}", fn)

    def _after_sweep(self, key, res, p):
        self.sweep_result = (key, res)
        for m, v, r in res:
            q = dict(p)
            q[key] = v
            self._add_history(m, q, r)
        self._draw_sweep()

    def _draw_sweep(self):
        if not self.sweep_result:
            return
        key, res = self.sweep_result
        out = self.sw_out.get()
        fig = self.sweep_plot.fig
        fig.clear()
        ax = fig.subplots()
        for m in ("ABM", "SD"):
            pts = [(v, r["summary"].get(out, np.nan)) for mm, v, r in res if mm == m]
            if pts:
                ax.plot(*zip(*pts), "o-", color=COLORS[m], label=m)
        ax.set_xlabel(f"{PRM.BY_KEY[key].label} ({key})")
        ax.set_ylabel(out)
        ax.set_title(f"{out} as {PRM.BY_KEY[key].label} changes")
        ax.legend()
        self.sweep_plot.draw()

    # ------------------------------------------------------------ SD step size
    def step_study(self):
        p = self.read_params()
        if p is None:
            return

        def fn():
            self.log("SD step-size study: Euler and RK2 against RK2 with dt = 1/16 day...")
            ref, rows = SD.step_size_study(p, get_world(PRM.full(p), self.log))
            for r in rows:
                self.log(f"  {r['method']:<5} dt={r['dt']:<6} robberies={r['robberies']:.3f} "
                         f"error={r['abs_error']:.4f}")
            return {"_callback": lambda _: self._draw_steps(ref, rows)}
        self.open_experiment(3)
        self.start("SD step-size study", fn)

    def _draw_steps(self, ref, rows):
        fig = self.step_plot.fig
        fig.clear()
        ax = fig.subplots()
        for m, c in (("Euler", PALETTE[3]), ("RK2", PALETTE[0])):
            pts = [(r["dt"], max(r["abs_error"], 1e-12)) for r in rows if r["method"] == m]
            ax.loglog(*zip(*pts), "o-", color=c, label=m)
        ax.set_xlabel("time step dt (days)")
        ax.set_ylabel("absolute error in total robberies")
        ax.set_title(f"SD integration error (reference RK2, dt = 1/16 day: {ref:.2f} robberies)")
        ax.grid(which="both")
        ax.legend()
        self.step_plot.draw()

    # ------------------------------------------------------------ export
    def export(self):
        if not self.history:
            messagebox.showinfo("Nothing to export", "Run a model first.")
            return
        folder = os.path.join(OUT_DIR, time.strftime("results_%Y%m%d_%H%M%S"))
        os.makedirs(folder, exist_ok=True)
        keys = list(PRM.defaults())
        names = []
        for h in self.history:
            names += [n for n in h["result"]["summary"] if n not in names]
        with open(os.path.join(folder, "runs.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["run", "model", "label"] + names + keys)
            for h in self.history:
                wr.writerow([h["id"], h["model"], h["label"]] +
                            [h["result"]["summary"].get(n, "") for n in names] +
                            [h["params"][k] for k in keys])
        for h in self.history:
            d = h["result"]["daily"]
            with open(os.path.join(folder, f"run{h['id']}_{h['model']}_daily.csv"), "w",
                      newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["day"] + list(SERIES))
                for i in range(len(d["robberies"])):
                    wr.writerow([i] + [f"{d[s][i]:.4f}" for s in SERIES])
            np.savetxt(os.path.join(folder, f"run{h['id']}_{h['model']}_cells.csv"),
                       h["result"]["cells"], fmt="%.4f", header="robberies per cell (cell order of the grid)")
        for name, fig in (("timeseries.png", self.ts_plot.fig), ("maps.png", self.map_tab.fig),
                          ("conditions.png", self.cond_plot.fig), ("sweep.png", self.sweep_plot.fig),
                          ("sd_live.png", self.sd_tab.plot.fig), ("abm_map.png", self.live_tab.fig)):
            if fig.axes:
                fig.savefig(os.path.join(folder, name), dpi=150)
        self.log(f"Results exported to {folder}")
        messagebox.showinfo("Exported", f"Saved to\n{folder}")


if __name__ == "__main__":
    App().mainloop()
