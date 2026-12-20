"""تعریف ستون‌ها و ویژگی‌های محاسبه‌شده؛ هم آموزش مدل و هم سایت از همین تعریف‌ها استفاده می‌کنند.

همه مبلغ‌ها در دیتاست «میلیون تومان» هستند (۱۰۰۰ یعنی یک میلیارد تومان).
"""
import numpy as np
import pandas as pd

TARGET = "default"            # ۱ = وام بازپرداخت نشد، ۰ = بدون تخلف پرداخت شد
RISK_CLASS = 1
ANNUAL_RATE = 0.23            # نرخ سالانه فرضی برای محاسبه قسط (فقط برای ساخت ویژگی‌های محاسبه‌شده)
MEDIUM_RISK = 0.30            # مرز ریسک متوسط در نمایش سایت (قرارداد نمایشی است)
NEIGHBORS = 50                # تعداد پرونده‌های مشابه
SAMPLE_ROWS = 10000           # تعداد ردیف نمونه که داخل سایت برای «پرونده‌های مشابه» می‌ماند

NUMERIC = [
    "age", "work_experience_years", "monthly_income", "account_balance",
    "existing_debt", "existing_installments", "active_loans", "credit_history_years",
    "credit_score", "late_payments_12m", "bounced_cheques_3y", "dependents",
    "loan_amount", "loan_term_months", "own_contribution_pct",
]
CATEGORICAL = ["employment_type", "loan_purpose", "collateral_type"]
RAW = NUMERIC + CATEGORICAL

# ویژگی‌هایی که از ستون‌های بالا محاسبه می‌شوند (ورودی کاربر نیستند)
DERIVED = ["installment", "installment_to_income", "total_burden", "debt_to_income", "loan_to_income"]
MODEL_NUMERIC = NUMERIC + DERIVED

CATEGORIES = {
    "employment_type": ["gov_employee", "private_employee", "self_employed", "contractor", "retired"],
    "loan_purpose": ["marriage", "housing", "car", "business", "education", "medical", "consumer"],
    "collateral_type": ["salary_deduction", "guarantor", "promissory_note", "property_deed", "bank_deposit", "vehicle_pledge"],
}


def monthly_installment(loan, term):
    """قسط ماهانه با فرمول اقساط مساوی (annuity)؛ جاوااسکریپت سایت همین فرمول را دارد."""
    r = ANNUAL_RATE / 12
    return loan * r / (1 - (1 + r) ** (-term))


def add_derived(df):
    """ویژگی‌های محاسبه‌شده را اضافه می‌کند. ترتیب عملیات با engine.js یکی است."""
    df = df.copy()
    installment = monthly_installment(df["loan_amount"].astype(float), df["loan_term_months"].astype(float))
    df["installment"] = installment
    df["installment_to_income"] = installment / df["monthly_income"]
    df["total_burden"] = (installment + df["existing_installments"]) / df["monthly_income"]
    df["debt_to_income"] = df["existing_debt"] / (df["monthly_income"] * 12)
    df["loan_to_income"] = df["loan_amount"] / (df["monthly_income"] * 12)
    return df
