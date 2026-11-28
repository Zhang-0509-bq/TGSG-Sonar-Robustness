"""Consistent publication figure export."""

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt

mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
    'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
})


def export(figure, stem):
    figure.savefig(stem.with_suffix('.pdf'), format='pdf')
    figure.savefig(stem.with_suffix('.png'), format='png', dpi=300)
    plt.close(figure)
