"""Figures for the walking isochrone analysis, shared by the CLI and the web page.

Functions return a matplotlib Figure; the caller saves it (file or BytesIO),
chooses the backend (Agg) and closes the figure.
"""
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from skimage.morphology import binary_erosion, disk


def heatmap_figure(img_gray, time_map, mask_portal, start, levels, title=None, figsize=(10, 10)):
    """Travel-time heatmap: viridis banded by `levels`, white isochrone lines, start marked with a star."""
    reachable = np.isfinite(time_map)
    vis_mask = binary_erosion(reachable, disk(2)) & (~mask_portal)
    vis_data = time_map.copy()                                                  #把走不到的地方挖空(nan),畫圖時變透明
    vis_data[~vis_mask] = np.nan

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img_gray, cmap='gray', alpha=0.4)                                 #把底圖變成灰階，調整透明度

    vis_portals = np.zeros(img_gray.shape)
    vis_portals[mask_portal] = 1
    ax.imshow(vis_portals, cmap='spring', alpha=np.where(mask_portal, 0.6, 0.0)) #把紅色的斑馬線特別標示出來

    bounds = sorted(set([0] + list(levels)))                                    #依等時圈分級上色(感知均勻的 viridis)
    cmap = plt.get_cmap('viridis', len(bounds) - 1).copy()                      #用複本，不改到全域色表
    cmap.set_bad('none')                                                        #nan走不到的地方設為全透明
    cmap.set_over('lightgray')                                                  #超過最大等級：淺灰
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    im = ax.imshow(vis_data, cmap=cmap, norm=norm, alpha=0.6)

    if np.nanmax(vis_data) > 1:                                                 #有數據才畫，在指定分鐘的位置畫白色等時線
        cs = ax.contour(vis_data, levels=sorted(levels), colors='white', linewidths=1.0, alpha=0.8)
        ax.clabel(cs, inline=True, fontsize=8, fmt='%.0f', colors='white')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend='max', ticks=bounds)
    cbar.set_label('Minutes', rotation=270, labelpad=10)

    ax.plot(start[1], start[0], 'w*', markersize=15, markeredgecolor='k')
    if title:
        ax.set_title(title, fontsize=14)
    ax.axis('off')
    return fig


def comparison_figure(t_before, t_after, start, title='Design Benefit: Improvement Map', figsize=(12, 12)):
    """Before/after difference map on a white background: blue = faster, gold = newly reachable."""
    mask_new_access = ~np.isfinite(t_before) & np.isfinite(t_after)            #標記新可達區域
    both = np.isfinite(t_before) & np.isfinite(t_after)
    diff = np.zeros_like(t_before)
    diff[both] = t_before[both] - t_after[both]
    mask_significant = (np.abs(diff) > 0.5) & both

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(np.ones_like(t_before), cmap='gray', vmin=0, vmax=1)              #白底(沒有 vmin/vmax 會畫成全黑)

    vis_diff = np.full(diff.shape, np.nan)
    vis_diff[mask_significant] = diff[mask_significant]
    im = ax.imshow(vis_diff, cmap='RdBu', vmin=-5, vmax=5, alpha=0.8)           #藍色改善，紅色變差

    vis_new = np.zeros((*diff.shape, 4))                                        #金色新可達區域
    vis_new[mask_new_access] = [1, 0.84, 0, 0.6]
    ax.imshow(vis_new)

    ax.plot(start[1], start[0], 'k*', markersize=20)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Time Saved (min)\n(Blue = Faster)', rotation=270, labelpad=20)
    ax.legend(handles=[Patch(facecolor='gold', edgecolor='none', label='New Access')], loc='upper right')
    if title:
        ax.set_title(title, fontsize=16)
    ax.axis('off')
    return fig
