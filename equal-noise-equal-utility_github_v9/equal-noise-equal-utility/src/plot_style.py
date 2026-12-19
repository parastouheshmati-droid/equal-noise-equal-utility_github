"""Shared matplotlib style for the conference figure."""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

for f in ['/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf',
          '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf',
          '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf',
          '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bolditalic.otf']:
    if os.path.exists(f): fm.fontManager.addfont(f)

OUT = '../figures'; os.makedirs(OUT, exist_ok=True)
COLW, PAGEW = 3.5, 7.16
DS = ['MotionSense', 'MHEALTH', 'UCI-HAR']
SINGLE, MULTI = '#0072B2', '#D55E00'
LEVEL = {'early': '#8F3A0A', 'feature': '#D55E00', 'late': '#EE9A5C'}
LMARK = {'early': 's', 'feature': '^', 'late': 'D'}
INK, GREY, LIGHT, GRID = '#1A1A1A', '#7A7A7A', '#CFCFCF', '#E9E9E9'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5, 'axes.titlelocation': 'left', 'axes.titlepad': 5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'axes.edgecolor': '#333333',
    'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': '#333333', 'ytick.color': '#333333',
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 3,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'lines.linewidth': 1.2, 'lines.markersize': 4, 'legend.frameon': False, 'legend.handlelength': 1.6,
    'legend.handletextpad': 0.4, 'legend.columnspacing': 1.4, 'legend.borderaxespad': 0,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400})



def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=300); plt.close(fig)


def top_legend(fig, handles, y=0.995, ncol=None, **kw):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol or len(handles), **kw)


def mk(color, marker='o', filled=True, ls='', ms=4.2, label=None, lw=1.2):
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=lw, ms=ms, mfc=color if filled else 'white',
                  mec=color, mew=0.9 if not filled else 0.5, label=label)


def full_key(acc):
    return max((k.split('|')[0] for k in acc), key=lambda s: s.count('+'))


