"""Walking isochrone core: cost map, travel-time map and statistics.

Pure functions only (numpy, scikit-image, scipy): no matplotlib, no file I/O,
no printing, no global settings. Shared by the CLI (isochrone-2.py) and the
Pyodide web page (index.html fetches this file).
"""
import csv
import io

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.graph import MCP_Geometric
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, binary_opening, disk, binary_dilation

DEFAULT_PALETTE = {
    'WALL':   [8, 8, 10],        #牆壁
    'ROAD':   [255, 255, 255],   #馬路
    'PLAZA':  [100, 211, 73],    #綠地
    'PORTAL': [226, 1, 19],      #斑馬線
    'STAIRS': [0, 112, 192],     #天橋/地下道樓梯(藍色)
}
#使用者類型：步速(公尺/分)與能否走樓梯
PROFILES = {
    'general':    {'speed': 80.0, 'stairs': True},
    'elderly':    {'speed': 60.0, 'stairs': True},
    'wheelchair': {'speed': 70.0, 'stairs': False},
}
#鋪面速度係數(相對步速)：0.5 = 走同樣距離要兩倍時間
DEFAULT_SPEED_FACTOR = {'PLAZA': 1.0, 'ALLEY': 0.9, 'STAIRS': 0.5}


def default_params(**overrides):
    """Return a fresh parameter dict; keyword overrides replace defaults (unknown keys raise KeyError)."""
    params = {
        'palette': {k: list(v) for k, v in DEFAULT_PALETTE.items()},
        'tolerance': 40.0,          #顏色容許誤差值
        'mpp': 0.8,                 #1像素距離多少公尺
        'ppm': 100.0,               #1分鐘走多少像素(步速/比例尺)
        'stairs_ok': True,          #能否走樓梯(輪椅不行)
        'speed_factor': dict(DEFAULT_SPEED_FACTOR),
        'crossing_model': 'linear', #'linear'：Base + 長度*Factor；'signal'：依號誌週期計算平均等待
        'penalty_base': 0.5,        #linear：起跳等待時間(分鐘)
        'penalty_factor': 0.06,     #linear：每公尺斑馬線長度增加的等待時間(分鐘)
        'signal_cycle_s': 120.0,    #signal：號誌週期(秒)
        'signal_red_s': 80.0,       #signal：行人紅燈秒數
        'gate_px': 10.0,            #斑馬線中線閘門寬度(像素)
    }
    unknown = set(overrides) - set(params)
    if unknown:
        raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
    params.update(overrides)
    params['palette'] = {**DEFAULT_PALETTE, **params['palette']}     #網頁只送四色時補上 STAIRS
    return params


def get_color_mask(img_rgb, target_color, tolerance):
    """Boolean mask of pixels within `tolerance` (RGB distance) of `target_color`."""
    target = np.array(target_color)
    dist = np.linalg.norm(img_rgb - target, axis=2)
    return dist < tolerance


def crossing_wait_minutes(length_m, params):
    """Minutes of waiting to cross one crosswalk of the given length."""
    if params['crossing_model'] == 'signal':
        #隨機抵達的平均等待 = 紅燈²/(2*週期)
        return (params['signal_red_s'] ** 2) / (2.0 * params['signal_cycle_s']) / 60.0
    return params['penalty_base'] + length_m * params['penalty_factor']


def build_model(img_rgb, params):
    """Classify the colour plan and build the walking cost maps (without / with crosswalks)."""
    if img_rgb.shape[-1] == 4:
        img_rgb = img_rgb[..., :3]
    palette = params['palette']
    tol = params['tolerance']
    mpp = params['mpp']
    ppm = params['ppm']
    speed_factor = params['speed_factor']

    mask_wall   = get_color_mask(img_rgb, palette['WALL'],   tol)                       #用顏色分類出不同元素
    mask_road   = get_color_mask(img_rgb, palette['ROAD'],   tol)
    mask_plaza  = get_color_mask(img_rgb, palette['PLAZA'],  tol)
    mask_portal = get_color_mask(img_rgb, palette['PORTAL'], tol)
    mask_stairs = get_color_mask(img_rgb, palette['STAIRS'], tol)
    mask_stairs = mask_stairs & (~mask_wall) & (~mask_portal)
    mask_road = mask_road & (~mask_wall) & (~mask_portal) & (~mask_plaza) & (~mask_stairs)
    mask_plaza = mask_plaza & (~mask_wall) & (~mask_portal) & (~mask_stairs)
    mask_portal = remove_small_objects(mask_portal, min_size=30)                        #消除過小雜訊
    img_gray = 0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]

    car_road_radius = (6.0 / 2) / mpp                                                   #路寬篩選縫合
    mask_wide_road = binary_opening(mask_road, disk(car_road_radius))
    mask_alley = mask_road & (~mask_wide_road)                                          #只保留窄巷
    mask_valid_dest = mask_plaza | mask_alley
    dist_dest = distance_transform_edt(~mask_valid_dest)
    dist_red = distance_transform_edt(~mask_portal)
    mask_bridge = (dist_dest < 4.0) & (dist_red < 4.0) & (~mask_wall) & (~mask_valid_dest) & (~mask_portal)

    labeled_portals, num_portals = label(mask_portal, return_num=True, connectivity=2)  #斑馬線的權重計算
    props = regionprops(labeled_portals)
    portal_coords = {p.label: p.coords for p in props}       #每條斑馬線的像素座標：只算一次，之後開關斑馬線都用它
    penalty = {}                                             #每條斑馬線過一次要多花的分鐘數
    portal_cost_map = np.ones(img_rgb.shape[:2])             #斑馬線像素的成本：一般為1(照步速走)，中線閘門另加等待
    for p in props:
        #斑馬線的長軸 = 橫越方向；把每個像素投影到長軸上，量出真實長度並找出中線
        r0, c0 = p.centroid
        dr, dc = np.cos(p.orientation), np.sin(p.orientation)
        t = (p.coords[:, 0] - r0) * dr + (p.coords[:, 1] - c0) * dc
        length_px = max(t.max() - t.min() + 1.0, 1.0)
        penalty[p.label] = crossing_wait_minutes(length_px * mpp, params)
        #閘門：以中線為中心、寬 gw 像素的帶狀區。橫越斑馬線一定會穿過閘門(8方向一步最多跨1.41像素)，
        #穿過時約多出 gw*(g-1) 的成本，所以 g = 1 + 等待像素/gw；沒有橫越(只走一小段)就不計等待。
        #實測各角度約為名目等待的 95%~112%(閘門 10 像素)；閘門最寬只用到斑馬線長度的一半
        gw = min(params['gate_px'], length_px / 2.0)
        gate = np.abs(t - np.median(t)) <= gw / 2.0
        g = 1.0 + penalty[p.label] * ppm / gw
        portal_cost_map[p.coords[gate, 0], p.coords[gate, 1]] = g

    costs_walk = np.full(img_rgb.shape[:2], np.inf)          #np.inf=完全不可通行(建築物、大馬路)，不會被「穿牆」
    costs_walk[mask_plaza] = 1.0 / speed_factor['PLAZA']     #成本 = 1/速度係數，越慢成本越高
    costs_walk[mask_alley] = 1.0 / speed_factor['ALLEY']
    costs_walk[mask_bridge] = 1.0
    if params['stairs_ok']:
        costs_walk[mask_stairs] = 1.0 / speed_factor['STAIRS']                          #輪椅不能走樓梯，維持 inf

    is_portal = labeled_portals > 0
    costs_all = costs_walk.copy()                            #所有斑馬線都打開的成本圖
    costs_all[is_portal] = portal_cost_map[is_portal]

    return {
        'img_gray': img_gray,
        'mask_portal': mask_portal,
        'labeled_portals': labeled_portals,
        'num_portals': num_portals,
        'portal_coords': portal_coords,
        'penalty': penalty,
        'costs_walk': costs_walk,
        'costs_all': costs_all,
    }


def start_is_valid(model, start):
    """True if (y, x) is inside the image and walkable without crosswalks (not in a building or road)."""
    sy, sx = start
    h, w = model['costs_walk'].shape
    return bool(0 <= sy < h and 0 <= sx < w and np.isfinite(model['costs_walk'][sy, sx]))


def connected_portals(model, start):
    """Labels of crosswalks touching the area reachable from `start` without crossing (ascending)."""
    cum_costs, _ = MCP_Geometric(model['costs_walk']).find_costs([start])    #不過斑馬線就走得到的範圍
    labels_rough, _ = label(np.isfinite(cum_costs), return_num=True, connectivity=1)
    mask_start_strict = labels_rough == labels_rough[start[0], start[1]]
    mask_dilated = binary_dilation(mask_start_strict, disk(4))                #修正圖有雜質，斑馬線與廣場有縫隙連不起來的問題
    return [pid for pid, coords in model['portal_coords'].items()
            if mask_dilated[coords[:, 0], coords[:, 1]].any()]


def time_map(costs, start, ppm):
    """Shortest walking time (minutes) from `start` to every pixel; unreachable = inf."""
    cum, _ = MCP_Geometric(costs).find_costs([start])        #像在起點倒了一桶水，每一點累積多少成本
    return cum / ppm


def branch_time_map(model, start, ppm, active_id, connected_ids):
    """Time map with only `active_id` open among the start-connected crosswalks (diagnostic)."""
    costs = model['costs_all'].copy()
    for pid in connected_ids:                                #同樣相連但不選擇的斑馬線關掉；遠方的斑馬線仍可繞路使用
        if pid != active_id:
            coords = model['portal_coords'][pid]
            costs[coords[:, 0], coords[:, 1]] = np.inf
    return time_map(costs, start, ppm)


def analyze(img_rgb, params, start, branches=True):
    """Full analysis of one plan; returns None if `start` (y, x) is not walkable.

    Result: {'final': time map, 'model': build_model(...), 'connected_ids': [...],
             'branches': [(id, time map), ...]  (empty when branches=False)}
    """
    start = (int(start[0]), int(start[1]))
    model = build_model(img_rgb, params)
    if not start_is_valid(model, start):
        return None
    ppm = params['ppm']
    connected_ids = connected_portals(model, start)
    branch_maps = []
    if branches:
        branch_maps = [(pid, branch_time_map(model, start, ppm, pid, connected_ids))
                       for pid in connected_ids]
    return {
        'final': time_map(model['costs_all'], start, ppm),   #所有斑馬線都可走，求真正的最短步行時間
        'model': model,
        'connected_ids': connected_ids,
        'branches': branch_maps,
    }


#統計 =====================================================================

def area_table(t_map, levels, mpp):
    """Reachable area within each level (cumulative, t <= L), plus a final 'all' row for every reachable pixel."""
    finite = np.isfinite(t_map)
    rows = []
    for level in sorted(levels):
        pixels = int(np.count_nonzero(finite & (t_map <= level)))
        rows.append({'level_min': level, 'pixels': pixels, 'area_m2': float(pixels * mpp ** 2)})
    pixels = int(np.count_nonzero(finite))
    rows.append({'level_min': 'all', 'pixels': pixels, 'area_m2': float(pixels * mpp ** 2)})
    return rows


def comparison_stats(t_before, t_after, mpp, levels):
    """Before/after metrics as an ordered list of (name, float); saved minutes > 0 means faster."""
    fb = np.isfinite(t_before)
    fa = np.isfinite(t_after)
    both = fb & fa
    saved = t_before[both] - t_after[both]
    px_area = mpp ** 2
    stats = [
        ('new_access_m2', float(np.count_nonzero(~fb & fa) * px_area)),
        ('lost_access_m2', float(np.count_nonzero(fb & ~fa) * px_area)),
        ('both_reachable_m2', float(np.count_nonzero(both) * px_area)),
        ('mean_saved_min', float(saved.mean()) if saved.size else float('nan')),
        ('median_saved_min', float(np.median(saved)) if saved.size else float('nan')),
    ]
    before = {r['level_min']: r['area_m2'] for r in area_table(t_before, levels, mpp)}
    after = {r['level_min']: r['area_m2'] for r in area_table(t_after, levels, mpp)}
    for level in sorted(levels):
        stats.append((f'area_delta_le_{level:g}min_m2', float(after[level] - before[level])))
    return stats


def rows_to_csv(header, rows):
    """CSV text ('\\n' line ends) from dict rows or sequence rows; floats formatted with 6 significant digits."""
    out = io.StringIO(newline='')
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(header)
    for row in rows:
        values = [row[k] for k in header] if isinstance(row, dict) else row
        writer.writerow([f'{v:.6g}' if isinstance(v, (float, np.floating)) else v for v in values])
    return out.getvalue()
