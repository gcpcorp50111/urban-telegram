import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from skimage import io

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                 #讓 runpy/其他資料夾執行時也找得到共用模組
import isochrone_core as core                                                   #演算法(與網頁版共用)
import isochrone_plot as iplot                                                  #畫圖(與網頁版共用)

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
    LEVELS = [1, 3, 5, 8, 10, 15, 20]   #等時圈分鐘數：熱力圖依此分級上色，也是面積統計的級距
    BRANCH_MAPS = True              #輸出每條斑馬線的分支圖(診斷用)；False 可省下大部分執行時間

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

def config_to_params(cfg):                                          #把 USER_CONFIG 轉成共用模組的參數
    return core.default_params(
        palette=cfg.COLOR_PALETTE,
        tolerance=cfg.COLOR_TOLERANCE,
        mpp=cfg.METERS_PER_PIXEL,
        ppm=pixels_per_minute(cfg),
        stairs_ok=cfg.PROFILES[cfg.PROFILE]['stairs'],
        speed_factor=cfg.SPEED_FACTOR,
        crossing_model=cfg.CROSSING_MODEL,
        penalty_base=cfg.PENALTY_BASE,
        penalty_factor=cfg.PENALTY_FACTOR,
        signal_cycle_s=cfg.SIGNAL_CYCLE_S,
        signal_red_s=cfg.SIGNAL_RED_S,
        gate_px=cfg.CROSSING_GATE_PX,
    )

def crossing_wait_minutes(cfg, length_m):                           #過一次斑馬線要等幾分鐘
    return core.crossing_wait_minutes(length_m, config_to_params(cfg))

#=========================================================================

def write_text(path, text):                                         #寫 UTF-8 文字檔(CSV)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)

def save_figure(fig, save_path, dpi):
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

def run_analysis_pipeline(image_path, output_folder, run_name):     #執行單張圖的完整分析流程，回傳最短時間圖(分鐘)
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
    params = config_to_params(cfg)
    result = core.analyze(img_rgb, params, cfg.START_POINT, branches=cfg.BRANCH_MAPS)
    if result is None:                                                      #起點不能在建築物和馬路裡面
        print(f" [{run_name}] 起點 ({cfg.START_POINT}) 落在無效區域，請調整起點位置後重試。")
        return None
    model = result['model']
    print(f"[{run_name}] 偵測到 {model['num_portals']} 條傳送門")
    print(f"[{run_name}] 起點連接分支: {len(result['connected_ids'])} 條")

    for active_id, t_map in result['branches']:                             #分支圖(診斷用)：一次只開一條與起點相連的斑馬線
        fig = iplot.heatmap_figure(model['img_gray'], t_map, model['mask_portal'], cfg.START_POINT, cfg.LEVELS,
                                   title=f"{run_name}: Branch #{active_id}")
        save_figure(fig, f"{output_folder}/Branch_Portal_{active_id:02d}.png", dpi=150)

    final_min_map = result['final']                                        #最終圖：所有斑馬線都可走
    fig = iplot.heatmap_figure(model['img_gray'], final_min_map, model['mask_portal'], cfg.START_POINT, cfg.LEVELS,
                               title=f"{run_name}: Final Stacked Analysis")
    save_figure(fig, f"{output_folder}/FINAL_Stacked.png", dpi=150)

    areas = core.area_table(final_min_map, cfg.LEVELS, cfg.METERS_PER_PIXEL)   #各等時圈內可到達的面積
    write_text(f"{output_folder}/areas.csv", core.rows_to_csv(['level_min', 'pixels', 'area_m2'], areas))

    return final_min_map

def generate_comparison_map(map_before, map_after, save_path):                      #生成設計介入前後的差異圖與統計
    print("\n[Comparison] 生成差異分析圖")
    if map_before is None or map_after is None:
        print("跳過對比圖：因為其中一張地圖生成失敗。")
        return None

    fig = iplot.comparison_figure(map_before, map_after, USER_CONFIG.START_POINT)
    save_figure(fig, save_path, dpi=300)
    print(f"差異圖已儲存: {save_path}")

    stats = core.comparison_stats(map_before, map_after, USER_CONFIG.METERS_PER_PIXEL, USER_CONFIG.LEVELS)
    stats_path = os.path.join(os.path.dirname(save_path), "COMPARISON_stats.csv")
    write_text(stats_path, core.rows_to_csv(['metric', 'value'], stats))
    print(f"差異統計已儲存: {stats_path}")
    return stats

def print_summary(matrix_existing, matrix_proposed, stats):                         #終端機摘要
    cfg = USER_CONFIG
    print("\n==== 摘要：各等時圈內可到達面積 (平方公尺) ====")
    print(f"{'分鐘':>6} {'現況':>12} {'設計後':>12} {'差':>12}")
    tables = [core.area_table(m, cfg.LEVELS, cfg.METERS_PER_PIXEL) if m is not None else None
              for m in (matrix_existing, matrix_proposed)]
    for i, level in enumerate(sorted(cfg.LEVELS) + ['all']):
        vals = [t[i]['area_m2'] if t else float('nan') for t in tables]
        label = f"<={level:g}" if level != 'all' else "全部"
        print(f"{label:>6} {vals[0]:>12,.0f} {vals[1]:>12,.0f} {vals[1] - vals[0]:>+12,.0f}")
    if stats:
        s = dict(stats)
        print("\n==== 摘要：設計前後差異 ====")
        print(f"新增可到達面積      {s['new_access_m2']:>12,.0f} 平方公尺")
        print(f"失去可到達面積      {s['lost_access_m2']:>12,.0f} 平方公尺")
        print(f"兩方案都可到達      {s['both_reachable_m2']:>12,.0f} 平方公尺")
        print(f"平均省下            {s['mean_saved_min']:>12.2f} 分鐘")
        print(f"中位數省下          {s['median_saved_min']:>12.2f} 分鐘")

#執行區
#=========================================================================
if __name__ == "__main__":
    cfg = USER_CONFIG

    #現況分析
    matrix_existing = run_analysis_pipeline(cfg.FILE_EXISTING, "folder_existing", "EXISTING")

    #設計後分析
    matrix_proposed = run_analysis_pipeline(cfg.FILE_PROPOSED, "folder_proposed", "PROPOSED")

    #差異比較
    stats = None
    if matrix_existing is not None and matrix_proposed is not None:
        stats = generate_comparison_map(matrix_existing, matrix_proposed, "COMPARISON_Diff_Map.png")

    print_summary(matrix_existing, matrix_proposed, stats)
    print("\n 所有分析工作完成")
