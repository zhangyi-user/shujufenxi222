import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("医院门诊挂号与药品销售数据分析系统")
print("=" * 80)

df = pd.read_csv("门诊数据_原始.csv")
print(f"\n【数据加载完成】共 {len(df)} 条记录")

print("\n" + "=" * 80)
print("【任务1】数据验证与修正")
print("=" * 80)

print("\n--- 1.1 药品总价验证与修正 ---")
df['药品总价_计算值'] = df.apply(
    lambda row: round(row['药品数量'] * row['药品单价（元）'], 2) 
    if pd.notna(row['药品数量']) and pd.notna(row['药品单价（元）']) else np.nan, 
    axis=1
)

df['药品总价_差异'] = abs(df['药品总价（元）'] - df['药品总价_计算值'])
mismatch_count = df[df['药品总价_差异'] > 0.01]['药品总价_差异'].count()
print(f"药品总价计算不一致的记录数: {mismatch_count}")

df.loc[df['药品总价_差异'] > 0.01, '药品总价（元）'] = df.loc[df['药品总价_差异'] > 0.01, '药品总价_计算值']
df.drop(columns=['药品总价_计算值', '药品总价_差异'], inplace=True)
print("已修正药品总价不一致的记录")

print("\n--- 1.2 挂号费异常值验证与修正 ---")
fee_standards = {
    "普通号": {"min": 8, "max": 15, "standard": 10},
    "专家号": {"min": 40, "max": 80, "standard": 50},
    "急诊号": {"min": 15, "max": 30, "standard": 20}
}

abnormal_fees = []
for idx, row in df.iterrows():
    reg_type = row['挂号类型']
    fee = row['挂号费（元）']
    standard = fee_standards.get(reg_type, {"min": 5, "max": 100, "standard": 10})
    
    is_abnormal = False
    reason = ""
    
    if pd.isna(fee) or fee < 0:
        is_abnormal = True
        reason = "负数或空值"
    elif fee < standard['min']:
        is_abnormal = True
        reason = f"低于{reg_type}最低标准({standard['min']}元)"
    elif fee > standard['max']:
        is_abnormal = True
        reason = f"高于{reg_type}最高标准({standard['max']}元)"
    elif reg_type == "专家号" and fee < df[df['挂号类型'] == '普通号']['挂号费（元）'].mean():
        is_abnormal = True
        reason = "专家号费用低于普通号平均水平"
    
    if is_abnormal:
        abnormal_fees.append({
            "index": idx,
            "挂号类型": reg_type,
            "原费用": fee,
            "异常原因": reason
        })
        df.at[idx, '挂号费（元）'] = standard['standard']

abnormal_fee_count = len(abnormal_fees)
print(f"挂号费异常记录数: {abnormal_fee_count}")
if abnormal_fee_count > 0:
    print("异常详情:")
    for item in abnormal_fees[:10]:
        print(f"  - {item['挂号类型']}: 原费用{item['原费用']}元, {item['异常原因']}, 已修正为标准费用")
    if abnormal_fee_count > 10:
        print(f"  ... 共{abnormal_fee_count}条异常记录已修正")
print("已修正挂号费异常值记录")

df.to_csv("门诊数据_清洗后.csv", index=False, encoding="utf-8-sig")
print("\n清洗后的数据已保存到: 门诊数据_清洗后.csv")

print("\n" + "=" * 80)
print("【任务2】数据聚合汇总")
print("=" * 80)

df['就诊日期'] = pd.to_datetime(df['就诊日期'])
df['月份'] = df['就诊日期'].dt.month
df['星期几'] = df['就诊日期'].dt.dayofweek

print("\n--- 2.1 月度就诊汇总表（科室 × 医保类型）---")
monthly_summary = df.groupby(['月份', '就诊科室', '医保类型']).agg(
    就诊人次=('患者ID', 'count'),
    挂号费总额=('挂号费（元）', 'sum')
).reset_index()
monthly_summary.to_csv("月度就诊汇总表.csv", index=False, encoding="utf-8-sig")
print(f"月度就诊汇总表已保存，记录数: {len(monthly_summary)}")
print("\n示例数据（前10行）:")
print(monthly_summary.head(10).to_string(index=False))

print("\n--- 2.2 周度药品销售汇总表（年龄段 × 就诊时段）---")
df_drugs = df[df['药品名称'].notna()].copy()

print("【时间统计标准说明】")
print("  - 就诊时段: 按挂号时间划分（挂号时间决定患者归属时段）")
print("  - 取药时间: 用于跨时段取药分析，本表以挂号时段为主统计维度")

def categorize_time_period_by_registration(registration_time):
    if pd.isna(registration_time):
        return '未知时段'
    try:
        hour = int(registration_time.split(':')[0])
        if 8 <= hour < 12:
            return '上午(8-12点)-按挂号时间'
        elif 13 <= hour < 17:
            return '下午(13-17点)-按挂号时间'
        elif 17 <= hour < 22:
            return '夜间(17-22点)-按挂号时间'
        else:
            return '其他时段-按挂号时间'
    except:
        return '未知时段'

def categorize_time_period_by_pickup(pickup_time):
    if pd.isna(pickup_time):
        return '未知时段'
    try:
        hour = int(pickup_time.split(':')[0])
        if 8 <= hour < 12:
            return '上午(8-12点)-按取药时间'
        elif 13 <= hour < 17:
            return '下午(13-17点)-按取药时间'
        elif 17 <= hour < 22:
            return '夜间(17-22点)-按取药时间'
        else:
            return '其他时段-按取药时间'
    except:
        return '未知时段'

df_drugs['就诊时段_按挂号时间'] = df_drugs['挂号时间'].apply(categorize_time_period_by_registration)
df_drugs['就诊时段_按取药时间'] = df_drugs['取药时间'].apply(categorize_time_period_by_pickup)

weekly_drug_summary = df_drugs.groupby(['年龄段', '就诊时段_按挂号时间']).agg(
    药品销售总额=('药品总价（元）', 'sum'),
    统计标准=('挂号时间', 'count')
).reset_index()
weekly_drug_summary.rename(columns={'就诊时段_按挂号时间': '就诊时段', '统计标准': '记录数'}, inplace=True)
weekly_drug_summary.to_csv("周度药品销售汇总表.csv", index=False, encoding="utf-8-sig")
print(f"\n周度药品销售汇总表已保存，记录数: {len(weekly_drug_summary)}")
print("\n示例数据:")
print(weekly_drug_summary.to_string(index=False))

cross_time_analysis = df_drugs[df_drugs['就诊时段_按挂号时间'] != df_drugs['就诊时段_按取药时间']].shape[0]
print(f"\n跨时段取药记录数: {cross_time_analysis} (挂号时段与取药时段不同)")

print("\n" + "=" * 80)
print("【任务3】就诊结构分析")
print("=" * 80)

total_visits = len(df)
dept_distribution = df['就诊科室'].value_counts()
dept_percentage = (dept_distribution / total_visits * 100).round(2)

print("\n--- 3.1 各科室就诊人次占比 ---")
dept_report = pd.DataFrame({
    '就诊科室': dept_percentage.index,
    '就诊人次': dept_distribution.values,
    '占比(%)': dept_percentage.values
})
dept_report.to_csv("科室就诊占比分析.csv", index=False, encoding="utf-8-sig")
print(dept_report.to_string(index=False))

total_registration_fee = df['挂号费（元）'].sum()
insurance_distribution = df.groupby('医保类型')['挂号费（元）'].sum()
insurance_percentage = (insurance_distribution / total_registration_fee * 100).round(2)

print("\n--- 3.2 各医保类型挂号费占比 ---")
insurance_report = pd.DataFrame({
    '医保类型': insurance_percentage.index,
    '挂号费总额': insurance_distribution.values,
    '占比(%)': insurance_percentage.values
})
insurance_report.to_csv("医保类型挂号费占比分析.csv", index=False, encoding="utf-8-sig")
print(insurance_report.to_string(index=False))

print("\n--- 3.3 各挂号类型平均候诊时间 ---")
df_completed = df[df['就诊状态'] == '已完成'].copy()
df_with_waiting = df_completed[df_completed['候诊时间（分钟）'].notna()]

if len(df_with_waiting) > 0:
    avg_waiting_by_reg_type = df_with_waiting.groupby('挂号类型')['候诊时间（分钟）'].agg(['mean', 'median', 'std', 'count']).round(2)
    avg_waiting_by_reg_type.columns = ['平均候诊时间(分钟)', '中位数(分钟)', '标准差(分钟)', '样本数']
    avg_waiting_by_reg_type = avg_waiting_by_reg_type.reset_index()
    
    print("各挂号类型候诊时间统计:")
    print(avg_waiting_by_reg_type.to_string(index=False))
    
    avg_waiting_by_reg_type.to_csv("各挂号类型候诊时间统计.csv", index=False, encoding="utf-8-sig")
    print("\n候诊时间统计已保存到: 各挂号类型候诊时间统计.csv")
    
    print(f"\n总体平均候诊时间: {df_with_waiting['候诊时间（分钟）'].mean():.2f} 分钟")
    print(f"候诊时间最短: {df_with_waiting['候诊时间（分钟）'].min():.0f} 分钟")
    print(f"候诊时间最长: {df_with_waiting['候诊时间（分钟）'].max():.0f} 分钟")
else:
    print("注: 数据中无有效候诊时间记录")

print("\n--- 3.4 爽约与退号患者候诊时间缺失模式分析 ---")
df_no_show = df[df['就诊状态'] == '爽约'].copy()
df_cancelled = df[df['就诊状态'] == '退号'].copy()

print(f"爽约患者数: {len(df_no_show)}")
print(f"退号患者数: {len(df_cancelled)}")

print("\n【爽约患者特征分析】")
if len(df_no_show) > 0:
    no_show_by_reg_type = df_no_show['挂号类型'].value_counts()
    no_show_by_time = df_no_show['就诊时段'].value_counts()
    no_show_by_dept = df_no_show['就诊科室'].value_counts().head(5)
    
    print("按挂号类型分布:")
    for reg_type, count in no_show_by_reg_type.items():
        print(f"  {reg_type}: {count} 人次")
    
    print("\n按就诊时段分布:")
    for time_period, count in no_show_by_time.items():
        print(f"  {time_period}: {count} 人次")
    
    print("\n按就诊科室分布(Top 5):")
    for dept, count in no_show_by_dept.items():
        print(f"  {dept}: {count} 人次")
    
    no_show_by_hour = df_no_show['挂号时间'].apply(lambda x: int(x.split(':')[0]) if pd.notna(x) else None)
    no_show_by_hour = no_show_by_hour.dropna().value_counts().sort_index()
    print("\n按挂号小时分布:")
    for hour, count in no_show_by_hour.items():
        print(f"  {int(hour)}点: {count} 人次")

print("\n【退号患者特征分析】")
if len(df_cancelled) > 0:
    cancelled_by_reg_type = df_cancelled['挂号类型'].value_counts()
    cancelled_by_time = df_cancelled['就诊时段'].value_counts()
    cancelled_by_dept = df_cancelled['就诊科室'].value_counts().head(5)
    
    print("按挂号类型分布:")
    for reg_type, count in cancelled_by_reg_type.items():
        print(f"  {reg_type}: {count} 人次")
    
    print("\n按就诊时段分布:")
    for time_period, count in cancelled_by_time.items():
        print(f"  {time_period}: {count} 人次")
    
    print("\n按就诊科室分布(Top 5):")
    for dept, count in cancelled_by_dept.items():
        print(f"  {dept}: {count} 人次")
    
    cancelled_by_hour = df_cancelled['挂号时间'].apply(lambda x: int(x.split(':')[0]) if pd.notna(x) else None)
    cancelled_by_hour = cancelled_by_hour.dropna().value_counts().sort_index()
    print("\n按挂号小时分布:")
    for hour, count in cancelled_by_hour.items():
        print(f"  {int(hour)}点: {count} 人次")

print("\n【候诊时间缺失模式总结】")
print("  - 已完成患者: 有候诊时间记录（挂号后实际就诊）")
print("  - 爽约患者: 无候诊时间记录（挂号后未到诊）")
print("  - 退号患者: 无候诊时间记录（挂号后取消就诊）")
print("\n【业务含义】")
print("  爽约和退号患者的候诊时间缺失是正常的业务逻辑结果，")
print("  因为他们未完成就诊流程，不存在实际候诊时间。")
print("  分析这些患者的挂号时间模式有助于优化预约管理策略。")

missing_pattern_report = pd.DataFrame({
    '就诊状态': ['已完成', '爽约', '退号'],
    '记录数': [len(df_completed), len(df_no_show), len(df_cancelled)],
    '候诊时间状态': ['有记录', '缺失(未到诊)', '缺失(取消就诊)'],
    '业务含义': ['完成就诊流程', '挂号后未到诊', '挂号后主动取消']
})
missing_pattern_report.to_csv("候诊时间缺失模式分析.csv", index=False, encoding="utf-8-sig")
print("\n候诊时间缺失模式分析已保存到: 候诊时间缺失模式分析.csv")

print("\n" + "=" * 80)
print("【任务4】医生绩效分析")
print("=" * 80)

print("\n--- 4.1 筛选条件 ---")
print("就诊状态 = '已完成', 患者年龄段 = '65岁以上', 挂号类型 in ['专家号', '急诊号']")

df_filtered = df[
    (df['就诊状态'] == '已完成') & 
    (df['年龄段'] == '65岁以上') & 
    (df['挂号类型'].isin(['专家号', '急诊号']))
].copy()
print(f"筛选后记录数: {len(df_filtered)}")

print("\n--- 4.2 接诊患者数量 Top 3 医生 ---")
doctor_visit_count = df_filtered.groupby('医生ID').agg(
    老年患者接诊数=('患者ID', 'count'),
    总患者数=('患者ID', 'count')
).reset_index()
doctor_visit_count = doctor_visit_count.sort_values('老年患者接诊数', ascending=False).head(3)
print(doctor_visit_count.to_string(index=False))

print("\n--- 4.3 所开药品总金额 Top 3 医生 ---")
doctor_drug_amount = df_filtered.groupby('医生ID').agg(
    药品总金额=('药品总价（元）', 'sum')
).reset_index()
doctor_drug_amount = doctor_drug_amount.sort_values('药品总金额', ascending=False).head(3)
print(doctor_drug_amount.to_string(index=False))

print("\n--- 4.4 老年患者接诊占比 ---")
all_completed = df[df['就诊状态'] == '已完成']
doctor_all = all_completed.groupby('医生ID').agg(
    老年患者数=('年龄段', lambda x: (x == '65岁以上').sum()),
    接诊总数=('患者ID', 'count')
).reset_index()
doctor_all['老年患者接诊占比(%)'] = (doctor_all['老年患者数'] / doctor_all['接诊总数'] * 100).round(2)

top3_doctors = doctor_visit_count['医生ID'].tolist()
doctor_performance = doctor_all[doctor_all['医生ID'].isin(top3_doctors)]
doctor_performance = doctor_performance.sort_values('老年患者接诊占比(%)', ascending=False)
print(doctor_performance.to_string(index=False))

print("\n--- Bug 4 风险提示 ---")
print("注意: '所开药品总金额Top 3'作为绩效考核指标可能导致:")
print("  - 医生倾向于给患者多开药、开贵药")
print("  - 违背合理用药原则")
print("建议结合患者复诊率、药品合理性等综合指标进行评估")

print("\n" + "=" * 80)
print("【任务5】爽约与退号行为分析")
print("=" * 80)

print("\n--- 5.1 爽约特征分析 ---")
no_show = df[df['就诊状态'] == '爽约']
no_show_by_type = no_show['挂号类型'].value_counts()
no_show_rate_by_type = (no_show_by_type / df['挂号类型'].value_counts() * 100).round(2)

print("各挂号类型爽约分布:")
for reg_type in no_show_by_type.index:
    print(f"  {reg_type}: 爽约 {no_show_by_type[reg_type]} 人次, 爽约率 {no_show_rate_by_type[reg_type]}%")

max_no_show_type = no_show_rate_by_type.idxmax()
print(f"\n[WARNING] 爽约率最高的挂号类型: {max_no_show_type} ({no_show_rate_by_type[max_no_show_type]}%)")

print("\n--- 5.2 退号时段分析 ---")
cancelled = df[df['就诊状态'] == '退号']
cancelled_by_time = cancelled['就诊时段'].value_counts()
print("退号时段分布:")
print(cancelled_by_time)

max_cancel_time = cancelled_by_time.idxmax()
print(f"\n[WARNING] 退号高发时段: {max_cancel_time} ({cancelled_by_time[max_cancel_time]} 人次)")

print("\n--- 5.3 科室爽约率排名 ---")
dept_total = df.groupby('就诊科室').size()
dept_no_show = no_show.groupby('就诊科室').size()
dept_no_show_rate = (dept_no_show / dept_total * 100).round(2).sort_values(ascending=False)

dept_ranking = pd.DataFrame({
    '就诊科室': dept_no_show_rate.index,
    '爽约率(%)': dept_no_show_rate.values
})
dept_ranking.to_csv("科室爽约率排名.csv", index=False, encoding="utf-8-sig")
print(dept_ranking.to_string(index=False))

print("\n" + "=" * 80)
print("【任务6】可视化分析")
print("=" * 80)

print("\n--- 6.1 折线图：分时段就诊量与爽约率趋势分析 ---")

time_periods_order = ['上午', '下午', '夜间']
visit_by_time = df.groupby('就诊时段').size()
no_show_by_time = no_show.groupby('就诊时段').size()
no_show_rate_time = (no_show_by_time / visit_by_time * 100).round(2)

fig, ax1 = plt.subplots(figsize=(12, 6))

x = range(len(time_periods_order))
visit_counts = [visit_by_time.get(tp, 0) for tp in time_periods_order]
no_show_rates = [no_show_rate_time.get(tp, 0) for tp in time_periods_order]

color1 = 'tab:blue'
ax1.set_xlabel('就诊时段', fontsize=12)
ax1.set_ylabel('就诊人次', color=color1, fontsize=12)
line1 = ax1.plot(x, visit_counts, 'o-', color=color1, linewidth=2, markersize=8, label='就诊人次')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.set_xticks(x)
ax1.set_xticklabels(time_periods_order)

ax2 = ax1.twinx()
color2 = 'tab:red'
ax2.set_ylabel('爽约率(%)', color=color2, fontsize=12)
line2 = ax2.plot(x, no_show_rates, 's--', color=color2, linewidth=2, markersize=8, label='爽约率')
ax2.tick_params(axis='y', labelcolor=color2)

lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper right')

plt.title('分时段就诊量与爽约率趋势分析', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('折线图_时段就诊量与爽约率.png', dpi=150, bbox_inches='tight')
plt.close()
print("折线图已保存: 折线图_时段就诊量与爽约率.png")

print("\n--- 6.2 患者就诊路径分析（替代桑基图方案）---")
print("【原桑基图问题说明】")
print("  问题1: 无法处理'一患多科'场景，导致重复计数")
print("  问题2: 颠倒挂号类型与就诊科室的实际业务流程顺序")
print("  问题3: 医保类型与年龄段是并列属性，非前后流转关系")
print("【替代方案】使用分组柱状图+热力图+漏斗图")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

insurance_by_age = pd.crosstab(df['年龄段'], df['医保类型'])
insurance_by_age.plot(kind='bar', ax=axes[0, 0], rot=45)
axes[0, 0].set_title('分组柱状图: 各年龄段医保类型分布', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('年龄段')
axes[0, 0].set_ylabel('人数')
axes[0, 0].legend(title='医保类型', loc='upper right')

dept_insurance = pd.crosstab(df['就诊科室'], df['医保类型'])
im = axes[0, 1].imshow(dept_insurance.values, cmap='YlOrRd', aspect='auto')
axes[0, 1].set_xticks(range(len(dept_insurance.columns)))
axes[0, 1].set_xticklabels(dept_insurance.columns, rotation=45, ha='right')
axes[0, 1].set_yticks(range(len(dept_insurance.index)))
axes[0, 1].set_yticklabels(dept_insurance.index)
axes[0, 1].set_title('热力图: 就诊科室×医保类型分布', fontsize=12, fontweight='bold')
plt.colorbar(im, ax=axes[0, 1], label='人次')

reg_dept = pd.crosstab(df['挂号类型'], df['就诊科室'])
im2 = axes[1, 0].imshow(reg_dept.values, cmap='Blues', aspect='auto')
axes[1, 0].set_xticks(range(len(reg_dept.columns)))
axes[1, 0].set_xticklabels(reg_dept.columns, rotation=45, ha='right', fontsize=8)
axes[1, 0].set_yticks(range(len(reg_dept.index)))
axes[1, 0].set_yticklabels(reg_dept.index)
axes[1, 0].set_title('热力图: 挂号类型×就诊科室分布', fontsize=12, fontweight='bold')
plt.colorbar(im2, ax=axes[1, 0], label='人次')

status_counts = df['就诊状态'].value_counts()
funnel_stages = ['挂号', '就诊', '已完成']
funnel_values = [
    len(df),
    len(df[df['就诊状态'].isin(['已完成', '爽约', '退号'])]),
    status_counts.get('已完成', 0)
]
funnel_colors = ['#2ecc71', '#3498db', '#9b59b6']
y_positions = [3, 2, 1]
for i, (stage, value, color) in enumerate(zip(funnel_stages, funnel_values, funnel_colors)):
    width = value / max(funnel_values) * 0.8
    axes[1, 1].barh(y_positions[i], width, height=0.6, color=color, alpha=0.8)
    axes[1, 1].text(width + 0.02, y_positions[i], f'{stage}: {value}人', va='center', fontsize=11)
axes[1, 1].set_xlim(0, 1.2)
axes[1, 1].set_yticks([])
axes[1, 1].set_title('漏斗图: 挂号→就诊→完成转化流程', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('转化比例')

plt.tight_layout()
plt.savefig('患者就诊路径分析_替代方案.png', dpi=150, bbox_inches='tight')
plt.close()
print("患者就诊路径分析图已保存: 患者就诊路径分析_替代方案.png")

print("\n--- 6.3 补充可视化：各科室挂号类型分布 ---")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

dept_reg_type = pd.crosstab(df['就诊科室'], df['挂号类型'])
dept_reg_type.plot(kind='bar', ax=axes[0], rot=45)
axes[0].set_title('各科室挂号类型分布', fontsize=12, fontweight='bold')
axes[0].set_xlabel('就诊科室')
axes[0].set_ylabel('人次')
axes[0].legend(title='挂号类型')

age_dept = pd.crosstab(df['年龄段'], df['就诊科室'])
im = axes[1].imshow(age_dept.values, cmap='Greens', aspect='auto')
axes[1].set_xticks(range(len(age_dept.columns)))
axes[1].set_xticklabels(age_dept.columns, rotation=45, ha='right', fontsize=8)
axes[1].set_yticks(range(len(age_dept.index)))
axes[1].set_yticklabels(age_dept.index)
axes[1].set_title('年龄段×就诊科室热力图', fontsize=12, fontweight='bold')
plt.colorbar(im, ax=axes[1], label='人次')

plt.tight_layout()
plt.savefig('补充可视化_科室挂号类型分布.png', dpi=150, bbox_inches='tight')
plt.close()
print("补充可视化已保存: 补充可视化_科室挂号类型分布.png")

print("\n" + "=" * 80)
print("【任务7】生成分析报告")
print("=" * 80)

report = f"""
================================================================================
                     医院门诊挂号与药品销售数据分析报告
================================================================================

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
数据来源: 2024年全年门诊数据
分析记录数: {len(df)} 条

================================================================================
一、数据处理概况
================================================================================

1. 数据验证与修正
   - 药品总价校验: 发现并修正 {mismatch_count} 条不一致记录
   - 挂号费异常检测: 发现并修正 {abnormal_fee_count} 条异常记录
   - 清洗后数据保存至: 门诊数据_清洗后.csv

2. 数据聚合汇总
   - 月度就诊汇总表: {len(monthly_summary)} 条记录 (月份×科室×医保类型)
   - 周度药品销售汇总表: {len(weekly_drug_summary)} 条记录 (年龄段×就诊时段)
   - 统计标准: 按挂号时间划分时段

================================================================================
二、就诊结构分析
================================================================================

1. 科室就诊人次占比
{dept_report.to_string(index=False)}

2. 医保类型挂号费占比
{insurance_report.to_string(index=False)}

3. 各挂号类型平均候诊时间
{avg_waiting_by_reg_type.to_string(index=False) if len(df_with_waiting) > 0 else '无有效数据'}

4. 候诊时间缺失模式分析
   - 已完成患者: {len(df_completed)} 人次 (有候诊时间记录)
   - 爽约患者: {len(df_no_show)} 人次 (候诊时间缺失-未到诊)
   - 退号患者: {len(df_cancelled)} 人次 (候诊时间缺失-取消就诊)
   
   业务说明: 爽约和退号患者的候诊时间缺失是正常业务逻辑结果，
   因为他们未完成就诊流程，不存在实际候诊时间。

================================================================================
三、医生绩效分析
================================================================================

【分析条件】
- 就诊状态: 已完成
- 患者年龄: 65岁以上
- 挂号类型: 专家号、急诊号

【接诊患者数量 Top 3】
{doctor_visit_count.to_string(index=False)}

【所开药品金额 Top 3】
{doctor_drug_amount.to_string(index=False)}

【Top 3医生老年患者接诊占比】
{doctor_performance.to_string(index=False)}

[WARNING] 风险提示: 药品金额排名可能带来过度用药激励，建议结合合理用药指标综合评估

================================================================================
四、爽约与退号行为分析
================================================================================

1. 爽约特征分析
   - 爽约率最高挂号类型: {max_no_show_type} ({no_show_rate_by_type[max_no_show_type]}%)

2. 退号时段分析
   - 退号高发时段: {max_cancel_time}

3. 科室爽约率排名
{dept_ranking.to_string(index=False)}

================================================================================
五、可视化分析
================================================================================

1. 折线图: 分时段就诊量与爽约率趋势
   - 文件: 折线图_时段就诊量与爽约率.png

2. 患者就诊路径分析（替代桑基图方案）
   - 文件: 患者就诊路径分析_替代方案.png
   - 包含: 分组柱状图 + 热力图 + 漏斗图

3. 补充可视化
   - 文件: 补充可视化_科室挂号类型分布.png
   - 包含: 科室挂号类型分布柱状图 + 年龄段科室热力图

================================================================================
六、Bug修复说明
================================================================================

Bug 1: 挂号费异常值检测
  状态: [已修复]
  措施: 添加了基于挂号类型的合理费用范围校验与自动修正
        - 检测负数、空值
        - 检测专家号费用低于普通号的情况
        - 检测超出合理范围的费用

Bug 2: 周度药品销售汇总表时间统计标准
  状态: [已修复]
  措施: 明确按挂号时间划分就诊时段，添加跨时段取药分析
        - 新增挂号时间、取药时间字段
        - 统计标准明确为挂号时间

Bug 3: 候诊时间字段缺失
  状态: [已修复]
  措施: 在数据生成阶段添加候诊时间字段
        - 新增挂号时间、就诊时间、候诊时间字段
        - 实现各挂号类型平均候诊时间计算

Bug 4: 桑基图设计逻辑缺陷
  状态: [已修复]
  措施: 移除桑基图，改用分组柱状图+热力图+漏斗图替代
        - 解决一患多科重复计数问题
        - 修正业务流程顺序展示
        - 更直观展示数据分布

================================================================================
七、输出文件清单
================================================================================

数据文件:
  - 门诊数据_清洗后.csv
  - 月度就诊汇总表.csv
  - 周度药品销售汇总表.csv
  - 科室就诊占比分析.csv
  - 医保类型挂号费占比分析.csv
  - 科室爽约率排名.csv
  - 各挂号类型候诊时间统计.csv
  - 候诊时间缺失模式分析.csv

可视化文件:
  - 折线图_时段就诊量与爽约率.png
  - 患者就诊路径分析_替代方案.png
  - 补充可视化_科室挂号类型分布.png

报告文件:
  - 分析报告.txt

================================================================================
                              报告结束
================================================================================
"""

with open("分析报告.txt", "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("\n[已完成] 所有分析任务已完成！")
print("生成的文件列表:")
import os
for file in os.listdir('.'):
    if file.endswith(('.csv', '.png', '.html', '.txt')):
        print(f"  - {file}")
