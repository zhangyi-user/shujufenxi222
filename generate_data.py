import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

patient_ids = [f"P{str(i).zfill(6)}" for i in range(1, 2001)]
patient_names = [f"患者{i}" for i in range(1, 2001)]
genders = ["男", "女"]
age_groups = ["0-17岁", "18-35岁", "36-50岁", "51-65岁", "65岁以上"]
insurance_types = ["职工医保", "居民医保", "自费", "商保"]
departments = ["内科", "外科", "儿科", "妇科", "骨科", "眼科", "耳鼻喉科", "皮肤科", "心内科", "内分泌科"]
registration_types = ["普通号", "专家号", "急诊号"]
payment_methods = ["窗口", "自助机", "APP"]
visit_statuses = ["已完成", "爽约", "退号"]
time_periods = ["上午", "下午", "夜间"]

medicine_names = [
    "阿莫西林胶囊", "布洛芬缓释胶囊", "感冒灵颗粒", "复方氨酚烷胺片", "头孢克肟分散片",
    "奥美拉唑肠溶胶囊", "硝苯地平缓释片", "阿司匹林肠溶片", "二甲双胍片", "格列齐特缓释片",
    "氯雷他定片", "维生素C片", "钙尔奇D片", "藿香正气水", "蒙脱石散",
    "阿奇霉素片", "左氧氟沙星片", "氨氯地平片", "厄贝沙坦片", "辛伐他汀片"
]

doctor_ids = [f"D{str(i).zfill(3)}" for i in range(1, 21)]

def generate_registration_fee(reg_type, dept):
    base_fees = {"普通号": 10, "专家号": 50, "急诊号": 20}
    fee = base_fees.get(reg_type, 10)
    if random.random() < 0.05:
        fee = fee * random.uniform(0.8, 1.2)
    return round(fee, 2)

def generate_time_fields(visit_date, visit_time):
    hour_ranges = {
        "上午": (8, 12),
        "下午": (13, 17),
        "夜间": (17, 22)
    }
    start_hour, end_hour = hour_ranges.get(visit_time, (8, 12))
    
    registration_hour = random.randint(start_hour, max(start_hour, end_hour - 1))
    registration_minute = random.randint(0, 59)
    registration_time = f"{registration_hour:02d}:{registration_minute:02d}"
    
    waiting_minutes = random.randint(5, 120)
    consultation_hour = registration_hour + (registration_minute + waiting_minutes) // 60
    consultation_minute = (registration_minute + waiting_minutes) % 60
    consultation_time = f"{consultation_hour:02d}:{consultation_minute:02d}"
    
    medicine_pickup_minutes = waiting_minutes + random.randint(10, 60)
    pickup_hour = registration_hour + (registration_minute + medicine_pickup_minutes) // 60
    pickup_minute = (registration_minute + medicine_pickup_minutes) % 60
    medicine_pickup_time = f"{pickup_hour:02d}:{pickup_minute:02d}"
    
    return registration_time, consultation_time, medicine_pickup_time, waiting_minutes

def generate_record(i):
    patient_id = random.choice(patient_ids)
    gender = random.choice(genders)
    age_group = random.choice(age_groups)
    insurance = random.choice(insurance_types)
    dept = random.choice(departments)
    reg_type = random.choice(registration_types)
    registration_fee = generate_registration_fee(reg_type, dept)
    
    base_date = datetime(2024, 1, 1) + timedelta(days=random.randint(0, 365))
    visit_date = base_date.strftime("%Y-%m-%d")
    visit_time = random.choice(time_periods)
    
    registration_time, consultation_time, medicine_pickup_time, waiting_minutes = generate_time_fields(visit_date, visit_time)
    
    doctor_id = random.choice(doctor_ids)
    payment_method = random.choice(payment_methods)
    
    has_medicine = random.random() < 0.7
    if has_medicine:
        medicine = random.choice(medicine_names)
        quantity = random.randint(1, 10)
        unit_price = round(random.uniform(5, 200), 2)
        total_price = round(quantity * unit_price, 2)
    else:
        medicine = None
        quantity = None
        unit_price = None
        total_price = None
        medicine_pickup_time = None
    
    status_weights = [0.75, 0.15, 0.10] if has_medicine else [0.5, 0.3, 0.2]
    status = random.choices(visit_statuses, weights=status_weights)[0]
    
    if status in ["爽约", "退号"]:
        consultation_time = None
        waiting_minutes = None
        medicine_pickup_time = None
    
    return {
        "患者ID": patient_id,
        "患者姓名": patient_names[random.randint(0, 1999)],
        "性别": gender,
        "年龄段": age_group,
        "医保类型": insurance,
        "就诊科室": dept,
        "挂号类型": reg_type,
        "挂号费（元）": registration_fee,
        "挂号时间": registration_time,
        "候诊时间（分钟）": waiting_minutes,
        "就诊时间": consultation_time,
        "取药时间": medicine_pickup_time,
        "药品名称": medicine,
        "药品数量": quantity,
        "药品单价（元）": unit_price,
        "药品总价（元）": total_price,
        "就诊日期": visit_date,
        "就诊时段": visit_time,
        "医生ID": doctor_id,
        "缴费方式": payment_method,
        "就诊状态": status
    }

print("正在生成模拟数据...")
records = [generate_record(i) for i in range(5000)]
df = pd.DataFrame(records)

df.to_csv("门诊数据_原始.csv", index=False, encoding="utf-8-sig")
print(f"已生成 {len(df)} 条模拟数据记录")
print(f"数据已保存到: 门诊数据_原始.csv")
print(f"\n数据概览:")
print(df.head(10))
print(f"\n数据统计:")
print(f"- 就诊状态分布: {df['就诊状态'].value_counts().to_dict()}")
print(f"- 挂号类型分布: {df['挂号类型'].value_counts().to_dict()}")
print(f"- 医保类型分布: {df['医保类型'].value_counts().to_dict()}")
