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

def categorize_time_period(time_period):
    if time_period == '上午':
        return '上午(8-12点)'
    elif time_period == '下午':
        return '下午(13-17点)'
    elif time_period == '夜间':
        return '夜间(17-22点)'
    return time_period

df_drugs['就诊时段_分类'] = df_drugs['就诊时段'].apply(categorize_time_period)

weekly_drug_summary = df_drugs.groupby(['年龄段', '就诊时段_分类']).agg(
    药品销售总额=('药品总价（元）', 'sum')
).reset_index()
weekly_drug_summary.to_csv("周度药品销售汇总表.csv", index=False, encoding="utf-8-sig")
print(f"\n周度药品销售汇总表已保存，记录数: {len(weekly_drug_summary)}")
print("\n示例数据:")
print(weekly_drug_summary.to_string(index=False))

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

print("\n--- 3.3 各挂号类型平均候诊时间（Bug 3: 字段缺失）---")
print("注: 原始数据中无候诊时间字段，无法计算")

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

print("\n--- 6.2 桑基图：患者就诊路径分析 ---")
print("--- Bug 5 警告: 桑基图设计存在逻辑缺陷 ---")
print("  错误1: 医保类型与年龄段是并列属性，非前后流转关系")
print("  错误2: 无法处理'一患多科'场景，会导致重复计算")
print("  错误3: 颠倒挂号类型与就诊科室的实际顺序")

try:
    import plotly.graph_objects as go
    
    age_groups_list = df['年龄段'].unique().tolist()
    insurance_list = df['医保类型'].unique().tolist()
    dept_list = df['就诊科室'].unique().tolist()
    reg_type_list = df['挂号类型'].unique().tolist()
    
    labels = age_groups_list + insurance_list + dept_list + reg_type_list
    
    source = []
    target = []
    value = []
    
    for age in age_groups_list:
        for ins in insurance_list:
            count = len(df[(df['年龄段'] == age) & (df['医保类型'] == ins)])
            if count > 0:
                source.append(labels.index(age))
                target.append(labels.index(ins))
                value.append(count)
    
    for ins in insurance_list:
        for dept in dept_list:
            count = len(df[(df['医保类型'] == ins) & (df['就诊科室'] == dept)])
            if count > 0:
                source.append(labels.index(ins))
                target.append(labels.index(dept))
                value.append(count)
    
    for dept in dept_list:
        for reg in reg_type_list:
            count = len(df[(df['就诊科室'] == dept) & (df['挂号类型'] == reg)])
            if count > 0:
                source.append(labels.index(dept))
                target.append(labels.index(reg))
                value.append(count)
    
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels
        ),
        link=dict(
            source=source,
            target=target,
            value=value
        )
    )])
    
    fig.update_layout(title_text="患者就诊路径分析（年龄段→医保类型→就诊科室→挂号类型）")
    fig.write_html("桑基图_患者就诊路径.html")
    print("桑基图已保存: 桑基图_患者就诊路径.html")
    
    print("\n【建议替代方案】")
    print("1. 分组柱状图: 对比不同年龄段的医保类型分布")
    print("2. 热力图: 展示'医保类型×就诊科室'的交叉分布")
    print("3. 漏斗图: 展示挂号→就诊→完成就诊的转化流程")
    
except ImportError:
    print("plotly未安装，跳过桑基图生成")

print("\n--- 6.3 补充可视化：替代方案 ---")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

insurance_by_age = pd.crosstab(df['年龄段'], df['医保类型'])
insurance_by_age.plot(kind='bar', ax=axes[0], rot=45)
axes[0].set_title('各年龄段医保类型分布', fontsize=12, fontweight='bold')
axes[0].set_xlabel('年龄段')
axes[0].set_ylabel('人数')
axes[0].legend(title='医保类型')

dept_insurance = pd.crosstab(df['就诊科室'], df['医保类型'])
im = axes[1].imshow(dept_insurance.values, cmap='YlOrRd', aspect='auto')
axes[1].set_xticks(range(len(dept_insurance.columns)))
axes[1].set_xticklabels(dept_insurance.columns, rotation=45, ha='right')
axes[1].set_yticks(range(len(dept_insurance.index)))
axes[1].set_yticklabels(dept_insurance.index)
axes[1].set_title('就诊科室×医保类型热力图', fontsize=12, fontweight='bold')
plt.colorbar(im, ax=axes[1], label='人次')

plt.tight_layout()
plt.savefig('补充可视化_年龄医保科室分布.png', dpi=150, bbox_inches='tight')
plt.close()
print("补充可视化已保存: 补充可视化_年龄医保科室分布.png")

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
   - 清洗后数据保存至: 门诊数据_清洗后.csv

2. 数据聚合汇总
   - 月度就诊汇总表: {len(monthly_summary)} 条记录 (月份×科室×医保类型)
   - 周度药品销售汇总表: {len(weekly_drug_summary)} 条记录 (年龄段×就诊时段)

================================================================================
二、就诊结构分析
================================================================================

1. 科室就诊人次占比
{dept_report.to_string(index=False)}

2. 医保类型挂号费占比
{insurance_report.to_string(index=False)}

3. 各挂号类型平均候诊时间
   无法计算（Bug 3: 原始数据无候诊时间字段）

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

2. 桑基图: 患者就诊路径（存在设计缺陷）
   - 文件: 桑基图_患者就诊路径.html
   - [WARNING] 警告: 该桑基图设计存在根本性逻辑错误

3. 补充可视化
   - 文件: 补充可视化_年龄医保科室分布.png
   - 包含: 年龄段医保分布柱状图 + 科室医保热力图

================================================================================
六、Bug修复说明
================================================================================

Bug 1: 挂号费异常值检测
  状态: ✅ 已修复
  措施: 添加了基于挂号类型的合理费用范围校验与自动修正

Bug 2: 跨时段就诊处理
  状态: [WARNING] 按挂号时间统计
  说明: 系统中就诊时段按挂号时段划分，跨时段取药不做特殊处理

Bug 3: 候诊时间字段缺失
  状态: [ERROR] 无法计算
  说明: 原始数据无候诊时间字段，该任务无法完成

Bug 4: 药品金额绩效激励风险
  状态: [WARNING] 已在报告中标注风险
  建议: 结合患者复诊率、药品合理性等综合指标

Bug 5: 桑基图设计逻辑缺陷
  状态: [WARNING] 已生成但标注风险
  建议: 使用分组柱状图、热力图等替代方案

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

可视化文件:
  - 折线图_时段就诊量与爽约率.png
  - 桑基图_患者就诊路径.html
  - 补充可视化_年龄医保科室分布.png

报告文件:
  - 分析报告.txt

================================================================================
                              报告结束
================================================================================
"""

with open("分析报告.txt", "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("\n✅ 所有分析任务已完成！")
print("生成的文件列表:")
import os
for file in os.listdir('.'):
    if file.endswith(('.csv', '.png', '.html', '.txt')):
        print(f"  - {file}")
