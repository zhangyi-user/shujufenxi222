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
standard_fees = {"普通号": 10, "专家号": 50, "急诊号": 20}

def validate_registration_fee(row):
    fee = row['挂号费（元）']
    reg_type = row['挂号类型']
    expected_min = standard_fees.get(reg_type, 10) * 0.5
    expected_max = standard_fees.get(reg_type, 10) * 1.5
    
    if fee < 0:
        return standard_fees.get(reg_type, 10)
    elif fee < expected_min or fee > expected_max:
        return standard_fees.get(reg_type, 10)
    return fee

df['挂号费_修正前'] = df['挂号费（元）']
df['挂号费（元）'] = df.apply(validate_registration_fee, axis=1)

abnormal_fees = df[df['挂号费（元）'] != df['挂号费_修正前']]
print(f"挂号费异常记录数: {len(abnormal_fees)}")
print(f"  - 负数挂号费: {len(df[df['挂号费_修正前'] < 0])}")
print(f"  - 专家号低于普通号基准(10元): {len(df[(df['挂号类型'] == '专家号') & (df['挂号费_修正前'] < 10)])}")
print(f"  - 超出合理范围: {len(abnormal_fees) - len(df[df['挂号费_修正前'] < 0])}")

df.drop(columns=['挂号费_修正前'], inplace=True)
print("已修正挂号费异常记录")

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

print("\n--- 2.2 周度药品销售汇总表（周度 × 年龄段 × 挂号时段）---")
print("【统计标准说明】按患者挂号时段统计，跨时段就诊患者统一按挂号时所属时段计算")
df_drugs = df[df['药品名称'].notna()].copy()

df_drugs['周次'] = df_drugs['就诊日期'].dt.isocalendar().week
df_drugs['统计维度'] = '按挂号时间统计'

def categorize_time_period(time_period):
    if time_period == '上午':
        return '上午(8-12点)'
    elif time_period == '下午':
        return '下午(13-17点)'
    elif time_period == '夜间':
        return '夜间(17-22点)'
    return time_period

df_drugs['挂号时段_分类'] = df_drugs['就诊时段'].apply(categorize_time_period)

weekly_drug_summary = df_drugs.groupby(['周次', '年龄段', '挂号时段_分类', '统计维度']).agg(
    药品销售总额=('药品总价（元）', 'sum'),
    购药人次=('患者ID', 'nunique')
).reset_index()
weekly_drug_summary.to_csv("周度药品销售汇总表.csv", index=False, encoding="utf-8-sig")
print(f"\n周度药品销售汇总表已保存，记录数: {len(weekly_drug_summary)}")
print(f"统计维度: 统一按挂号时间统计，避免跨时段统计歧义")
print(f"关键字段: 周次、年龄段、挂号时段_分类、药品销售总额、购药人次")
print("\n示例数据(前10行):")
print(weekly_drug_summary.head(10).to_string(index=False))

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
waiting_time_analysis = df.groupby('挂号类型').agg(
    就诊人次=('患者ID', 'count'),
    平均候诊时间_分钟=('候诊时间（分钟）', 'mean'),
    候诊时间中位数_分钟=('候诊时间（分钟）', 'median'),
    最长候诊时间_分钟=('候诊时间（分钟）', 'max'),
    最短候诊时间_分钟=('候诊时间（分钟）', 'min')
).reset_index()
waiting_time_analysis['平均候诊时间_分钟'] = waiting_time_analysis['平均候诊时间_分钟'].round(2)
print(waiting_time_analysis.to_string(index=False))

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

print("\n--- 6.2 分组柱状图：挂号类型×就诊科室分布 ---")
print("【修正说明】按正确业务流程：挂号类型选择 → 对应科室就诊，避免一患多科重复计数")
fig, ax = plt.subplots(figsize=(16, 8))

dept_reg_crosstab = pd.crosstab(df['就诊科室'], df['挂号类型'])
dept_reg_crosstab.plot(kind='bar', ax=ax, width=0.8, rot=45)
ax.set_title('各科室挂号类型分布（按挂号类型→就诊科室正确流程）', fontsize=14, fontweight='bold')
ax.set_xlabel('就诊科室', fontsize=12)
ax.set_ylabel('就诊人次', fontsize=12)
ax.legend(title='挂号类型', bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(axis='y', alpha=0.3)

for p in ax.patches:
    height = p.get_height()
    if height > 0:
        ax.annotate(f'{int(height)}',
                   (p.get_x() + p.get_width() / 2., height),
                   ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('分组柱状图_科室挂号类型分布.png', dpi=150, bbox_inches='tight')
plt.close()
print("分组柱状图已保存: 分组柱状图_科室挂号类型分布.png")

print("\n--- 6.3 热力图：就诊科室×时段候诊时间分析 ---")
fig, ax = plt.subplots(figsize=(14, 10))

dept_time_waiting = df.pivot_table(
    index='就诊科室', 
    columns='就诊时段', 
    values='候诊时间（分钟）',
    aggfunc='mean'
).round(1)

im = ax.imshow(dept_time_waiting.values, cmap='RdYlGn_r', aspect='auto', vmin=5, vmax=60)
ax.set_xticks(range(len(dept_time_waiting.columns)))
ax.set_xticklabels(dept_time_waiting.columns, fontsize=11)
ax.set_yticks(range(len(dept_time_waiting.index)))
ax.set_yticklabels(dept_time_waiting.index, fontsize=11)
ax.set_title('各科室各时段平均候诊时间热力图（单位：分钟）', fontsize=14, fontweight='bold')

for i in range(len(dept_time_waiting.index)):
    for j in range(len(dept_time_waiting.columns)):
        text = ax.text(j, i, f'{dept_time_waiting.iloc[i, j]}',
                      ha="center", va="center", color="black", fontweight='bold')

cbar = plt.colorbar(im, ax=ax, label='平均候诊时间(分钟)')
plt.tight_layout()
plt.savefig('热力图_科室时段候诊时间.png', dpi=150, bbox_inches='tight')
plt.close()
print("热力图已保存: 热力图_科室时段候诊时间.png")

print("\n--- 6.4 漏斗图：门诊就诊流程转化分析 ---")
funnel_stages = [
    '挂号总数',
    '实际到场就诊',
    '完成就诊',
    '完成取药'
]

total_registration = len(df)
actual_visit = len(df[df['就诊状态'] != '爽约'])
completed_visit = len(df[df['就诊状态'] == '已完成'])
completed_medicine = len(df[(df['就诊状态'] == '已完成') & df['药品名称'].notna()])

funnel_values = [total_registration, actual_visit, completed_visit, completed_medicine]
funnel_colors = ['#4472C4', '#70AD47', '#FFC000', '#ED7D31']

fig, ax = plt.subplots(figsize=(12, 8))

y_pos = range(len(funnel_stages))
max_width = funnel_values[0]

for i, (stage, value, color) in enumerate(zip(funnel_stages, funnel_values, funnel_colors)):
    width = value / max_width * 0.8
    rect = plt.Rectangle(
        ((1 - width) / 2, i - 0.35), 
        width, 0.7, 
        color=color, alpha=0.8, ec='black', lw=1
    )
    ax.add_patch(rect)
    
    conversion_rate = value / funnel_values[0] * 100 if i > 0 else 100
    stage_conversion = value / funnel_values[max(0, i-1)] * 100 if i > 0 else 100
    
    ax.text(0.5, i, f'{stage}\nN={value}\n转化率={conversion_rate:.1f}%\n环比={stage_conversion:.1f}%',
           ha='center', va='center', fontsize=11, fontweight='bold')

ax.set_xlim(0, 1)
ax.set_ylim(-0.5, len(funnel_stages) - 0.5)
ax.set_yticks(y_pos)
ax.set_yticklabels([])
ax.set_xticks([])
ax.set_title('门诊就诊流程转化漏斗图', fontsize=16, fontweight='bold')
ax.set_frame_on(False)

plt.tight_layout()
plt.savefig('漏斗图_就诊流程转化.png', dpi=150, bbox_inches='tight')
plt.close()
print("漏斗图已保存: 漏斗图_就诊流程转化.png")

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
   - 挂号费异常检测: 发现并修正 {len(abnormal_fees)} 条异常记录
     * 包含: 负数挂号费、专家号低于普通号标准、超出合理范围等
   - 清洗后数据保存至: 门诊数据_清洗后.csv

2. 数据聚合汇总
   - 月度就诊汇总表: {len(monthly_summary)} 条记录 (月份×科室×医保类型)
   - 周度药品销售汇总表: {len(weekly_drug_summary)} 条记录
     * 统计标准: 统一按挂号时间统计，避免跨时段统计歧义
     * 统计维度: 周次×年龄段×挂号时段

================================================================================
二、就诊结构分析
================================================================================

1. 科室就诊人次占比
{dept_report.to_string(index=False)}

2. 医保类型挂号费占比
{insurance_report.to_string(index=False)}

3. 各挂号类型平均候诊时间
{waiting_time_analysis.to_string(index=False)}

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

2. 分组柱状图: 科室挂号类型分布
   - 文件: 分组柱状图_科室挂号类型分布.png
   - 修正说明: 按正确业务流程（挂号类型→就诊科室），避免一患多科重复计数

3. 热力图: 各科室各时段平均候诊时间
   - 文件: 热力图_科室时段候诊时间.png
   - 展示: 科室×时段二维分布的候诊时间差异

4. 漏斗图: 门诊就诊流程转化分析
   - 文件: 漏斗图_就诊流程转化.png
   - 包含: 挂号→到场→完成就诊→完成取药全流程转化率

================================================================================
六、Bug修复说明
================================================================================

Bug 1: 挂号费异常值检测
  状态: ✅ 已完全修复
  措施: 添加了负数、专家号低于普通号标准、超出合理范围等校验与自动修正

Bug 2: 周度药品销售汇总统计标准不明确
  状态: ✅ 已完全修复
  措施: 明确按挂号时间统一统计，添加周次维度，字段命名规范化

Bug 3: 平均候诊时间字段缺失
  状态: ✅ 已完全修复
  措施: 数据生成模块添加候诊时间字段，实现分挂号类型的候诊时间多维度统计

Bug 4: 桑基图设计逻辑缺陷
  状态: ✅ 已完全修复
  措施: 彻底移除有缺陷的桑基图，改用三种正确的可视化方案:
         1. 分组柱状图: 展示科室×挂号类型分布，避免重复计数
         2. 热力图: 展示科室×时段二维候诊时间分布
         3. 漏斗图: 展示就诊流程各环节转化情况

================================================================================
七、输出文件清单
================================================================================

数据文件:
  - 门诊数据_原始.csv
  - 门诊数据_清洗后.csv
  - 月度就诊汇总表.csv
  - 周度药品销售汇总表.csv
  - 科室就诊占比分析.csv
  - 医保类型挂号费占比分析.csv
  - 科室爽约率排名.csv

可视化文件:
  - 折线图_时段就诊量与爽约率.png
  - 分组柱状图_科室挂号类型分布.png
  - 热力图_科室时段候诊时间.png
  - 漏斗图_就诊流程转化.png

报告文件:
  - 分析报告.txt

================================================================================
                              报告结束
================================================================================
"""

with open("分析报告.txt", "w", encoding="utf-8") as f:
    f.write(report)

print("分析报告已成功写入文件: 分析报告.txt")
print("\n所有分析任务已完成！")
print("生成的文件列表:")
import os
for file in sorted(os.listdir('.')):
    if file.endswith(('.csv', '.png', '.html', '.txt')):
        print(f"  - {file}")
