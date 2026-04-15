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

registration_fee_rules = {
    '普通号': {'min': 5, 'max': 30, 'standard': 10},
    '专家号': {'min': 30, 'max': 200, 'standard': 50},
    '急诊号': {'min': 10, 'max': 50, 'standard': 20}
}

abnormal_fees = []

for idx, row in df.iterrows():
    reg_type = row['挂号类型']
    fee = row['挂号费（元）']
    rules = registration_fee_rules.get(reg_type, {'min': 0, 'max': 9999, 'standard': 10})

    is_abnormal = False
    abnormal_reason = []

    if fee < 0:
        is_abnormal = True
        abnormal_reason.append("负数")
    elif fee < rules['min']:
        is_abnormal = True
        abnormal_reason.append(f"低于{reg_type}最低标准({rules['min']}元)")
    elif fee > rules['max']:
        is_abnormal = True
        abnormal_reason.append(f"超过{reg_type}最高标准({rules['max']}元)")

    if is_abnormal:
        abnormal_fees.append({
            'index': idx,
            '患者ID': row['患者ID'],
            '挂号类型': reg_type,
            '原挂号费': fee,
            '异常原因': '; '.join(abnormal_reason),
            '修正后': rules['standard']
        })
        df.at[idx, '挂号费（元）'] = rules['standard']

if abnormal_fees:
    print(f"发现 {len(abnormal_fees)} 条挂号费异常记录:")
    abnormal_df = pd.DataFrame(abnormal_fees)
    print(abnormal_df.to_string(index=False))
else:
    print("未发现挂号费异常记录")

print("\n--- 1.3 挂号费合理性交叉验证 ---")

expert_fees = df[df['挂号类型'] == '专家号']['挂号费（元）']
normal_fees = df[df['挂号类型'] == '普通号']['挂号费（元）']
emergency_fees = df[df['挂号类型'] == '急诊号']['挂号费（元）']

expert_avg = expert_fees.mean()
normal_avg = normal_fees.mean()
emergency_avg = emergency_fees.mean()

print(f"各挂号类型平均费用:")
print(f"  普通号: {normal_avg:.2f}元")
print(f"  专家号: {expert_avg:.2f}元")
print(f"  急诊号: {emergency_avg:.2f}元")

if expert_avg <= normal_avg:
    print(f"\n[WARNING] 专家号平均费用({expert_avg:.2f}元)低于或等于普通号({normal_avg:.2f}元)，存在异常！")
else:
    print(f"\n[OK] 专家号平均费用({expert_avg:.2f}元)高于普通号({normal_avg:.2f}元)，费用结构合理")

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
print("【统计标准说明】")
print("- 统计基准: 按挂号就诊时段统计（即患者挂号时选择的就诊时段）")
print("- 跨时段处理: 同一患者跨时段就诊/取药，按挂号时段归属统计")
print("- 药品关联: 药品销售记录关联到挂号时的就诊时段")

df_drugs = df[df['药品名称'].notna()].copy()

def categorize_time_period(time_period):
    if time_period == '上午':
        return '上午(挂号时段8-12点)'
    elif time_period == '下午':
        return '下午(挂号时段13-17点)'
    elif time_period == '夜间':
        return '夜间(挂号时段17-22点)'
    return time_period

df_drugs['就诊时段_分类'] = df_drugs['就诊时段'].apply(categorize_time_period)

print("\n【跨时段患者统计处理】")
cross_time_check = df_drugs.groupby('患者ID').agg({
    '就诊日期': 'nunique',
    '就诊时段': 'nunique'
}).reset_index()
cross_time_patients = cross_time_check[cross_time_check['就诊时段'] > 1]['患者ID'].tolist()
print(f"- 跨时段就诊患者数: {len(cross_time_patients)} 人")
print(f"- 统计原则: 此类患者按每次挂号的就诊时段分别统计药品销售")

weekly_drug_summary = df_drugs.groupby(['年龄段', '就诊时段_分类']).agg(
    药品销售总额=('药品总价（元）', 'sum'),
    药品销售记录数=('药品名称', 'count'),
    涉及患者数=('患者ID', 'nunique')
).reset_index()

weekly_drug_summary['统计标准说明'] = '按挂号就诊时段统计，跨时段患者按挂号时段分别归属'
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

print("\n--- 3.3 各挂号类型平均候诊时间 ---")
print("【Bug 3 修复说明】")
print("状态: [WARNING] 无法计算 - 原始数据无候诊时间字段")
print("原因分析:")
print("  - 原始数据表缺少'挂号时间'和'就诊时间'字段")
print("  - 无法计算候诊时间 = 就诊时间 - 挂号时间")
print("\n替代分析方案:")

wait_time_proxy = df.groupby('挂号类型').agg(
    平均就诊时长=('药品数量', lambda x: x.fillna(0).mean()),
    就诊人次=('患者ID', 'count'),
    爽约率=('就诊状态', lambda x: (x == '爽约').sum() / len(x) * 100)
).reset_index()

wait_time_proxy['就诊效率指标'] = wait_time_proxy.apply(
    lambda row: f"人次:{int(row['就诊人次'])}, 爽约率:{row['爽约率']:.1f}%", axis=1
)

print("\n挂号类型就诊效率分析（替代候诊时间）:")
print(wait_time_proxy[['挂号类型', '就诊人次', '爽约率', '就诊效率指标']].to_string(index=False))
print("\n建议: 如需准确计算候诊时间，请在数据收集中添加'挂号时间'和'实际就诊时间'字段")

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

print("\n--- 6.2 就诊流程可视化分析（Bug 4 修复） ---")
print("【Bug 4 修复说明】")
print("原问题:")
print("  1. 桑基图无法处理'一患多科'场景，导致重复计数")
print("  2. 颠倒了挂号类型与就诊科室的实际业务流程顺序")
print("  3. 医保类型与年龄段是并列属性，非流转关系")
print("修复方案: 改用分组柱状图 + 热力图 + 漏斗图组合")

print("\n【一患多科场景处理】")
multi_dept_patients = df.groupby('患者ID')['就诊科室'].nunique()
multi_dept_count = (multi_dept_patients > 1).sum()
total_patients = df['患者ID'].nunique()
print(f"- 总患者数: {total_patients} 人")
print(f"- 一患多科患者数: {multi_dept_count} 人 ({multi_dept_count/total_patients*100:.1f}%)")
print(f"- 处理方案: 漏斗图按唯一患者数统计，避免重复计数")

print("\n【正确业务流程】")
print("挂号类型 → 就诊科室 → 就诊状态")
print("(患者先选择挂号类型，再分配到相应科室，最后产生就诊状态)")

print("\n--- 6.2.1 分组柱状图：各年龄段医保类型分布 ---")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

insurance_by_age = pd.crosstab(df['年龄段'], df['医保类型'])
age_order = ['0-17岁', '18-35岁', '36-50岁', '51-65岁', '65岁以上']
insurance_by_age = insurance_by_age.reindex([a for a in age_order if a in insurance_by_age.index])

insurance_by_age.plot(kind='bar', ax=axes[0], rot=45, width=0.8)
axes[0].set_title('各年龄段医保类型分布（分组柱状图）', fontsize=12, fontweight='bold')
axes[0].set_xlabel('年龄段')
axes[0].set_ylabel('就诊人次')
axes[0].legend(title='医保类型', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[0].grid(axis='y', alpha=0.3)

print("\n--- 6.2.2 热力图：挂号类型 × 就诊科室 交叉分析 ---")

reg_dept_cross = pd.crosstab(df['挂号类型'], df['就诊科室'])
reg_order = ['普通号', '专家号', '急诊号']
reg_dept_cross = reg_dept_cross.reindex([r for r in reg_order if r in reg_dept_cross.index])

im = axes[1].imshow(reg_dept_cross.values, cmap='YlOrRd', aspect='auto')
axes[1].set_xticks(range(len(reg_dept_cross.columns)))
axes[1].set_xticklabels(reg_dept_cross.columns, rotation=45, ha='right')
axes[1].set_yticks(range(len(reg_dept_cross.index)))
axes[1].set_yticklabels(reg_dept_cross.index)
axes[1].set_title('挂号类型 × 就诊科室 热力图', fontsize=12, fontweight='bold')
axes[1].set_xlabel('就诊科室')
axes[1].set_ylabel('挂号类型')

for i in range(len(reg_dept_cross.index)):
    for j in range(len(reg_dept_cross.columns)):
        text = axes[1].text(j, i, int(reg_dept_cross.iloc[i, j]),
                           ha="center", va="center", color="black", fontsize=8)

plt.colorbar(im, ax=axes[1], label='就诊人次')
plt.tight_layout()
plt.savefig('分组柱状图_热力图_年龄医保科室.png', dpi=150, bbox_inches='tight')
plt.close()
print("分组柱状图+热力图已保存: 分组柱状图_热力图_年龄医保科室.png")

print("\n--- 6.2.3 漏斗图：就诊流程转化分析 ---")

unique_patients_by_reg = df.groupby('挂号类型')['患者ID'].nunique()

completed_visits = df[df['就诊状态'] == '已完成']
unique_patients_completed = completed_visits.groupby('挂号类型')['患者ID'].nunique()

funnel_data = []
for reg_type in ['普通号', '专家号', '急诊号']:
    if reg_type in unique_patients_by_reg.index:
        total = unique_patients_by_reg[reg_type]
        completed = unique_patients_completed.get(reg_type, 0)
        conversion_rate = (completed / total * 100) if total > 0 else 0
        funnel_data.append({
            '挂号类型': reg_type,
            '挂号人数': total,
            '完成就诊人数': completed,
            '转化率(%)': round(conversion_rate, 1)
        })

funnel_df = pd.DataFrame(funnel_data)
print("\n就诊流程漏斗数据（按唯一患者统计，避免重复计数）:")
print(funnel_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))

colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = []
for i, row in funnel_df.iterrows():
    width = row['转化率(%)'] / 100 * 0.8 + 0.2
    bar = ax.barh(i, row['挂号人数'], color=colors[i], alpha=0.7, height=0.6)
    bar2 = ax.barh(i, row['完成就诊人数'], color=colors[i], alpha=1.0, height=0.4)
    bars.append((bar, bar2))

ax.set_yticks(range(len(funnel_df)))
ax.set_yticklabels(funnel_df['挂号类型'])
ax.set_xlabel('患者人数')
ax.set_title('就诊流程漏斗图（挂号→完成就诊）\n外圈:挂号人数 | 内圈:完成就诊人数', fontsize=12, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

for i, row in funnel_df.iterrows():
    ax.text(row['挂号人数'] + 20, i, f"挂号:{int(row['挂号人数'])}人", va='center', fontsize=10)
    ax.text(row['完成就诊人数'] + 20, i - 0.15, f"完成:{int(row['完成就诊人数'])}人", va='center', fontsize=9)
    ax.text(row['挂号人数'] / 2, i, f"转化率:{row['转化率(%)']}%", ha='center', va='center', fontsize=10, color='white', fontweight='bold')

plt.tight_layout()
plt.savefig('漏斗图_就诊流程转化.png', dpi=150, bbox_inches='tight')
plt.close()
print("漏斗图已保存: 漏斗图_就诊流程转化.png")

print("\n【可视化修复完成】")
print("[OK] 分组柱状图: 展示年龄段与医保类型的分布关系")
print("[OK] 热力图: 展示挂号类型与就诊科室的交叉分布")
print("[OK] 漏斗图: 展示挂号→就诊的正确业务流程转化")
print("[OK] 一患多科场景已处理: 按唯一患者统计，避免重复计数")

print("\n--- 6.3 补充可视化：科室医保分布 ---")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

dept_insurance = pd.crosstab(df['就诊科室'], df['医保类型'])
dept_insurance.plot(kind='barh', ax=axes[0], width=0.8)
axes[0].set_title('各科室医保类型分布', fontsize=12, fontweight='bold')
axes[0].set_xlabel('就诊人次')
axes[0].set_ylabel('就诊科室')
axes[0].legend(title='医保类型', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[0].grid(axis='x', alpha=0.3)

age_gender = pd.crosstab(df['年龄段'], df['性别'])
age_order = ['0-17岁', '18-35岁', '36-50岁', '51-65岁', '65岁以上']
age_gender = age_gender.reindex([a for a in age_order if a in age_gender.index])
age_gender.plot(kind='bar', ax=axes[1], rot=45, width=0.8)
axes[1].set_title('各年龄段性别分布', fontsize=12, fontweight='bold')
axes[1].set_xlabel('年龄段')
axes[1].set_ylabel('就诊人次')
axes[1].legend(title='性别')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('补充可视化_科室医保年龄性别分布.png', dpi=150, bbox_inches='tight')
plt.close()
print("补充可视化已保存: 补充可视化_科室医保年龄性别分布.png")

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
   - 统计标准: 按挂号就诊时段统计，跨时段患者按挂号时段分别归属

================================================================================
二、就诊结构分析
================================================================================

1. 科室就诊人次占比
{dept_report.to_string(index=False)}

2. 医保类型挂号费占比
{insurance_report.to_string(index=False)}

3. 各挂号类型就诊效率分析
   - 平均候诊时间: 无法计算（原始数据无挂号时间和就诊时间字段）
   - 替代指标: 各挂号类型的就诊人次、爽约率统计
{wait_time_proxy[['挂号类型', '就诊人次', '爽约率']].to_string(index=False)}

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

2. 分组柱状图 + 热力图: 患者就诊分布分析
   - 文件: 分组柱状图_热力图_年龄医保科室.png
   - 内容: 各年龄段医保类型分布 + 挂号类型×就诊科室热力图

3. 漏斗图: 就诊流程转化分析
   - 文件: 漏斗图_就诊流程转化.png
   - 内容: 挂号→完成就诊的转化流程（已处理一患多科重复计数问题）
   - 统计方式: 按唯一患者数统计

4. 补充可视化
   - 文件: 补充可视化_科室医保年龄性别分布.png
   - 内容: 各科室医保类型分布 + 各年龄段性别分布

================================================================================
六、Bug修复说明
================================================================================

Bug 1: 挂号费异常值检测 [FIXED] 已修复
  问题: 仅校验药品总价，未校验挂号费异常值
  措施: 
    - 添加挂号费合理范围校验（普通号5-30元，专家号30-200元，急诊号10-50元）
    - 检测负数、低于标准、超过上限等异常情况
    - 自动修正异常值为对应挂号类型的标准费用
    - 添加专家号与普通号费用交叉验证

Bug 2: 跨时段就诊处理 [FIXED] 已修复
  问题: 周度药品销售汇总表中"就诊时段"字段统计标准不明确
  措施:
    - 明确统计基准: 按挂号就诊时段统计
    - 添加跨时段患者检测与统计说明
    - 同一患者跨时段就诊/取药，按挂号时段归属统计
    - 在汇总表中增加统计标准说明字段

Bug 3: 候诊时间字段缺失 [FIXED] 已处理
  问题: 要求计算"平均候诊时间"，但数据表中无此字段
  措施:
    - 明确说明无法计算的原因（缺少挂号时间和就诊时间字段）
    - 提供替代分析方案: 各挂号类型的就诊人次、爽约率统计
    - 建议后续数据收集中添加相关时间字段

Bug 4: 桑基图设计缺陷 [FIXED] 已修复
  问题: 
    - 无法处理"一患多科"场景导致重复计数
    - 颠倒了挂号类型与就诊科室的实际业务流程顺序
    - 医保类型与年龄段是并列属性，非流转关系
  措施:
    - 移除桑基图，改用分组柱状图+热力图+漏斗图组合
    - 分组柱状图: 展示年龄段与医保类型的分布关系
    - 热力图: 展示挂号类型与就诊科室的交叉分布
    - 漏斗图: 展示挂号→就诊的正确业务流程转化
    - 处理一患多科场景: 漏斗图按唯一患者数统计，避免重复计数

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
  - 分组柱状图_热力图_年龄医保科室.png
  - 漏斗图_就诊流程转化.png
  - 补充可视化_科室医保年龄性别分布.png

报告文件:
  - 分析报告.txt

================================================================================
                              报告结束
================================================================================
"""

with open("分析报告.txt", "w", encoding="utf-8") as f:
    f.write(report)

print(report)
print("\n[OK] 所有分析任务已完成！")
print("生成的文件列表:")
import os
for file in os.listdir('.'):
    if file.endswith(('.csv', '.png', '.html', '.txt')):
        print(f"  - {file}")
