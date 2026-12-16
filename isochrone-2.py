import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from skimage.graph import MCP_Geometric
from skimage.morphology import remove_small_objects, binary_opening, disk, binary_erosion, binary_dilation
from skimage.measure import label, regionprops
from scipy.ndimage import distance_transform_edt
import os

#=========================================================================
class USER_CONFIG:
    #檔案設定
    FILE_EXISTING = "site_existing.jpg"   #設計前圖片
    FILE_PROPOSED = "site_design.jpg"     #設計後圖片
    
    #起點座標 (Y, X) - Y=垂直, X=水平
    START_POINT = (500, 1100) 

    #顏色定義 (RGB)
    COLOR_PALETTE = {
        'WALL':   [8, 8, 10],      #牆壁 
        'ROAD':   [255, 255, 255], #馬路
        'PLAZA':  [100, 211, 73],  #綠地
        'PORTAL': [226, 1, 19],    #斑馬線
        'STAIRS': [0, 112, 192]    #天橋/地下道樓梯(藍色)
    }
    COLOR_TOLERANCE = 40.0 #顏色容許誤差值

    #使用者類型：步速(公尺/分)與能否走樓梯
    PROFILE = 'general'             #'general' 一般成人、'elderly' 長者、'wheelchair' 輪椅
    PROFILES = {
        'general':    {'speed': 80.0, 'stairs': True},
        'elderly':    {'speed': 60.0, 'stairs': True},
        'wheelchair': {'speed': 70.0, 'stairs': False},
    }
    #鋪面速度係數(相對步速)：0.5 = 走同樣距離要兩倍時間
    SPEED_FACTOR = {
        'PLAZA':  1.0,              #人行道、廣場
        'ALLEY':  0.9,              #與機車共用的窄巷
        'STAIRS': 0.5,              #樓梯
    }

    #分析參數
    METERS_PER_PIXEL = 0.8          #1像素距離多少公尺
    MAX_VISUAL_TIME = 20.0          #熱力圖最大顯示分鐘數(與下同)
    LEVELS = [1, 3, 5, 8, 10, 15, 20]   #顯示熱力圖等時圈分鐘數

    #過斑馬線的等待時間：每次橫越計一次
    CROSSING_MODEL = 'linear'       #'linear'：Base + 長度*Factor；'signal'：依號誌週期計算平均等待
    PENALTY_BASE = 0.5              #linear：起跳等待時間(分鐘)
    PENALTY_FACTOR = 0.06           #linear：每公尺斑馬線長度增加的等待時間(分鐘)
    SIGNAL_CYCLE_S = 120.0          #signal：號誌週期(秒)
    SIGNAL_RED_S = 80.0             #signal：行人紅燈(含閃燈不可走)秒數；隨機抵達的平均等待 = 紅燈²/(2*週期)
    CROSSING_GATE_PX = 10.0         #等待時間放在斑馬線中線這麼寬(像素)的「閘門」上；太窄時斜向斑馬線會少算等待

def walk_speed(cfg):                                                #目前使用者類型的步速(公尺/分)
    return cfg.PROFILES[cfg.PROFILE]['speed']

def pixels_per_minute(cfg):                                         #1分鐘走多少像素，由步速與比例尺換算
    return walk_speed(cfg) / cfg.METERS_PER_PIXEL

def crossing_wait_minutes(cfg, length_m):                           #過一次斑馬線要等幾分鐘
    if cfg.CROSSING_MODEL == 'signal':
        return (cfg.SIGNAL_RED_S ** 2) / (2.0 * cfg.SIGNAL_CYCLE_S) / 60.0
    return cfg.PENALTY_BASE + length_m * cfg.PENALTY_FACTOR

#=========================================================================

def get_color_mask(img_rgb, target_color, tolerance):               #計算顏色遮罩
    target = np.array(target_color)
    dist = np.linalg.norm(img_rgb - target, axis=2)
    return dist < tolerance

def run_analysis_pipeline(image_path, output_folder, run_name):     #執行單張圖的完整分析流程
    cfg = USER_CONFIG
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    print(f"\n[{run_name}] 正在處理: {image_path}")
    
    try:
        img_rgb = io.imread(image_path)
        if img_rgb.shape[-1] == 4: img_rgb = img_rgb[..., :3]
    except FileNotFoundError:
        print(f" 錯誤: 找不到檔案。 {image_path}")
        return None

    print(f"[{run_name}] 進行顏色與雜訊處理...")
    mask_wall   = get_color_mask(img_rgb, cfg.COLOR_PALETTE['WALL'],   cfg.COLOR_TOLERANCE) #用顏色分類出不同元素
    mask_road   = get_color_mask(img_rgb, cfg.COLOR_PALETTE['ROAD'],   cfg.COLOR_TOLERANCE)
    mask_plaza  = get_color_mask(img_rgb, cfg.COLOR_PALETTE['PLAZA'],  cfg.COLOR_TOLERANCE)
    mask_portal = get_color_mask(img_rgb, cfg.COLOR_PALETTE['PORTAL'], cfg.COLOR_TOLERANCE)
    mask_stairs = get_color_mask(img_rgb, cfg.COLOR_PALETTE['STAIRS'], cfg.COLOR_TOLERANCE)
    mask_stairs = mask_stairs & (~mask_wall) & (~mask_portal)
    mask_road = mask_road & (~mask_wall) & (~mask_portal) & (~mask_plaza) & (~mask_stairs)
    mask_plaza = mask_plaza & (~mask_wall) & (~mask_portal) & (~mask_stairs)
    mask_portal = remove_small_objects(mask_portal, min_size=30)                            #消除過小雜訊
    img_gray = 0.299 * img_rgb[:,:,0] + 0.587 * img_rgb[:,:,1] + 0.114 * img_rgb[:,:,2]

    car_road_radius = (6.0 / 2) / cfg.METERS_PER_PIXEL                                      #路寬篩選縫合
    mask_wide_road = binary_opening(mask_road, disk(car_road_radius))
    mask_alley = mask_road & (~mask_wide_road)                                              #只保留窄巷
    mask_valid_dest = mask_plaza | mask_alley
    dist_dest = distance_transform_edt(~mask_valid_dest)
    dist_red = distance_transform_edt(~mask_portal)
    mask_bridge = (dist_dest < 4.0) & (dist_red < 4.0) & (~mask_wall) & (~mask_valid_dest) & (~mask_portal)

    labeled_portals, num_portals = label(mask_portal, return_num=True, connectivity=2)      #斑馬線的權重計算
    props = regionprops(labeled_portals)
    ppm = pixels_per_minute(cfg)
    penalty_dict = {}                                                                       #每條斑馬線過一次要多花的分鐘數
    portal_cost_map = np.ones(img_rgb.shape[:2])                                            #斑馬線像素的成本：一般為1(照步速走)，中線閘門另加等待
    for p in props:
        #斑馬線的長軸 = 橫越方向；把每個像素投影到長軸上，量出真實長度並找出中線
        r0, c0 = p.centroid
        dr, dc = np.cos(p.orientation), np.sin(p.orientation)
        t = (p.coords[:, 0] - r0) * dr + (p.coords[:, 1] - c0) * dc
        length_px = max(t.max() - t.min() + 1.0, 1.0)
        penalty_dict[p.label] = crossing_wait_minutes(cfg, length_px * cfg.METERS_PER_PIXEL)
        #閘門：以中線為中心、寬 gw 像素的帶狀區。橫越斑馬線一定會穿過閘門(8方向一步最多跨1.41像素)，
        #穿過時約多出 gw*(g-1) 的成本，所以 g = 1 + 等待像素/gw；沒有橫越(只走一小段)就不計等待。
        #實測各角度約為名目等待的 95%~112%(閘門 10 像素)；閘門最寬只用到斑馬線長度的一半
        gw = min(cfg.CROSSING_GATE_PX, length_px / 2.0)
        gate = np.abs(t - np.median(t)) <= gw / 2.0
        g = 1.0 + penalty_dict[p.label] * ppm / gw
        portal_cost_map[p.coords[gate, 0], p.coords[gate, 1]] = g

    print(f"[{run_name}] 偵測到 {num_portals} 條傳送門")                                     #告訴你有幾條斑馬線，之後再針對起點附近的計算時間

    costs_walk = np.full(img_rgb.shape[:2], np.inf)                                         #np.inf=完全不可通行(建築物、大馬路)，不會被「穿牆」
    costs_walk[mask_plaza] = 1.0 / cfg.SPEED_FACTOR['PLAZA']                                #成本 = 1/速度係數，越慢成本越高
    costs_walk[mask_alley] = 1.0 / cfg.SPEED_FACTOR['ALLEY']
    costs_walk[mask_bridge] = 1.0
    if cfg.PROFILES[cfg.PROFILE]['stairs']:
        costs_walk[mask_stairs] = 1.0 / cfg.SPEED_FACTOR['STAIRS']                          #輪椅不能走樓梯，維持 inf

    sy, sx = cfg.START_POINT                                                                #偵測有效起點，不能在建築物和馬路裡面
    h, w = costs_walk.shape
    if not (0 <= sy < h and 0 <= sx < w) or not np.isfinite(costs_walk[sy, sx]):
        print(f" [{run_name}] 起點 ({cfg.START_POINT}) 落在無效區域，請調整起點位置後重試。")
        return None

    mcp = MCP_Geometric(costs_walk)                                                         #MCP_Geometric是skimage裡面的演算法，像在起點倒了一桶水
    cum_costs, _ = mcp.find_costs([cfg.START_POINT])                                        #每一個點累積了多少成本，走不到的地方是 inf

    mask_start_rough = np.isfinite(cum_costs)                                               #不過斑馬線就走得到的範圍，用來找與起點相連的斑馬線
    labels_rough, _ = label(mask_start_rough, return_num=True, connectivity=1)
    start_id = labels_rough[cfg.START_POINT[0], cfg.START_POINT[1]]
    mask_start_strict = (labels_rough == start_id)              
    
    mask_dilated = binary_dilation(mask_start_strict, disk(4))                              #修正圖有雜質，斑馬線與廣場有縫隙連不起來的問題
    connected_ids = []
    for p in props:
        if np.any((labeled_portals == p.label) & mask_dilated):
            connected_ids.append(p.label)
            
    print(f"[{run_name}] 起點連接分支: {len(connected_ids)} 條")

    is_portal = labeled_portals > 0
    costs_all = costs_walk.copy()                                   #所有斑馬線都打開的成本圖
    costs_all[is_portal] = portal_cost_map[is_portal]

    for active_id in connected_ids:               #分支圖(診斷用)：一次只開一條與起點相連的斑馬線，看它服務哪些範圍
        costs = costs_all.copy()
        closed = [pid for pid in connected_ids if pid != active_id]
        costs[np.isin(labeled_portals, closed)] = np.inf    #同樣相連但不選擇的斑馬線關掉；遠方的斑馬線仍可繞路使用

        mcp = MCP_Geometric(costs)                #設定好門的開關後，開始計算路徑需要的時間
        cum, _ = mcp.find_costs([cfg.START_POINT])
        t_map = cum / ppm

        plot_heatmap(img_gray, t_map, mask_portal, active_id,               #想看到每分支的圖都跑出來
                     f"{output_folder}/Branch_Portal_{active_id:02d}.png",
                     title=f"{run_name}: Branch #{active_id}")

    mcp = MCP_Geometric(costs_all)                #最終圖：所有斑馬線都可走，求真正的最短步行時間
    cum, _ = mcp.find_costs([cfg.START_POINT])
    final_min_map = cum / ppm

    plot_heatmap(img_gray, final_min_map, mask_portal, None,                #以最短時間生成最終圖
                 f"{output_folder}/FINAL_Stacked.png",
                 title=f"{run_name}: Final Stacked Analysis")
    
    return final_min_map

def plot_heatmap(img_gray, time_map, mask_portal, active_id, save_path, title):
    cfg = USER_CONFIG
    
    reachable = np.isfinite(time_map)
    vis_mask = binary_erosion(reachable, disk(2)) & (~mask_portal)
    vis_data = time_map.copy()                                                      #把走不到的地方挖空(nan),畫圖時變透明
    vis_data[~vis_mask] = np.nan
    
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img_gray, cmap='gray', alpha=0.4)                                     #把底圖變成灰階，調整透明度
    
    vis_portals = np.zeros(img_gray.shape)
    vis_portals[mask_portal] = 1
    ax.imshow(vis_portals, cmap='spring', alpha=np.where(mask_portal, 0.6, 0.0))    #把紅色的斑馬線特別標示出來
    
    cmap = plt.cm.jet
    cmap.set_bad('none')                                                            #nan走不到的地方設為全透明
    im = ax.imshow(vis_data, cmap=cmap, alpha=0.6, vmin=0, vmax=cfg.MAX_VISUAL_TIME)#鎖定顏色範圍，藍色(冷/快)，紅色(熱/慢)
    
    if np.nanmax(vis_data) > 1:                                                     #如果有數據才畫，在我們指定分鐘(1/3/5...)的位置畫線
        CS = ax.contour(vis_data, levels=cfg.LEVELS, colors='white', linewidths=1.0, alpha=0.8)
        ax.clabel(CS, inline=True, fontsize=8, fmt='%.0f', colors='white')
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Minutes', rotation=270, labelpad=10)
    
    ax.plot(cfg.START_POINT[1], cfg.START_POINT[0], 'w*', markersize=15, markeredgecolor='k')
    ax.set_title(title, fontsize=14)
    ax.axis('off')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def generate_comparison_map(map_before, map_after, save_path):                      #生成設計介入前後的差異圖(COMPARISON_Diff_Map.png)
    print("\n[Comparison] 生成差異分析圖")
    if map_before is None or map_after is None: 
        print("跳過對比圖：因為其中一張地圖生成失敗。")
        return

    t_before = map_before.copy()
    t_after = map_after.copy()
    
    mask_new_access = ~np.isfinite(t_before) & np.isfinite(t_after)                          #標記新可達區域
    
    both = np.isfinite(t_before) & np.isfinite(t_after)
    diff = np.zeros_like(t_before)
    diff[both] = t_before[both] - t_after[both]
    mask_significant = (np.abs(diff) > 0.5) & both
    
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(np.ones_like(t_before), cmap='gray')
    
    vis_diff = np.full(diff.shape, np.nan)
    vis_diff[mask_significant] = diff[mask_significant]
    
    im = ax.imshow(vis_diff, cmap=plt.cm.RdBu, vmin=-5, vmax=5, alpha=0.8)  #藍色改善，紅色變差
    
    vis_new = np.zeros((*diff.shape, 4))                                    #金色新可達區域
    vis_new[mask_new_access] = [1, 0.84, 0, 0.6] 
    ax.imshow(vis_new)
    
    start = USER_CONFIG.START_POINT
    ax.plot(start[1], start[0], 'k*', markersize=20)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Time Saved (min)\n(Blue = Faster)', rotation=270, labelpad=20)
    
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='gold', edgecolor='none', label='New Access')]
    ax.legend(handles=legend_elements, loc='upper right')
    
    ax.set_title(f"Design Benefit: Improvement Map", fontsize=16)
    ax.axis('off')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"差異圖已儲存: {save_path}")

#執行區
#=========================================================================
if __name__ == "__main__":
    cfg = USER_CONFIG
    
    #現況分析
    matrix_existing = run_analysis_pipeline(cfg.FILE_EXISTING, "folder_existing", "EXISTING")
    
    #設計後分析
    matrix_proposed = run_analysis_pipeline(cfg.FILE_PROPOSED, "folder_proposed", "PROPOSED")
    
    #差異比較
    if matrix_existing is not None and matrix_proposed is not None:
        generate_comparison_map(matrix_existing, matrix_proposed, "COMPARISON_Diff_Map.png")
    
    print("\n 所有分析工作完成")