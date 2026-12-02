"""Compatibility layer for the figstyle2 Figure 6 script (fig6_final.py, via fig46_helpers_fs2.py) after fig57_helpers
moved to figstyle3. Identical to fig57_helpers except that Page.panel() does not apply the figstyle3 title rules
(the figstyle2 titles of Figure 6 are longer than 60 characters). Remove together with fig46_helpers_fs2.py when
Figure 6 is redrawn on figstyle3."""
import figstyle3 as _fs3
from fig57_helpers import *          # noqa: F401,F403  (R, FIG, PT, CONFIG_COLOR, strip, donors, Source, Checks, report_page ...)
import fig57_helpers as _h


class Page(_h.Page):
    def panel(self, letter, x, y, title=None):
        yy = 1 - (y + 2.5) / self.H
        self.fig.text(x / self.W, yy, letter, fontsize=_fs3.FS["letter"], fontweight="bold", va="baseline", ha="left")
        if title:
            self.fig.text((x + 5.0) / self.W, yy, title, fontsize=_fs3.FS["title"], va="baseline", ha="left")
