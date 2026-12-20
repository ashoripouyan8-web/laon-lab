"""ساخت دیتاست شبیه‌سازی‌شده وام ایرانی (به تومان).

توجه: این داده واقعی نیست. هیچ بانکی داده مشتریانش را منتشر نمی‌کند، پس رابطه‌ها را خودمان
با منطق بانکی (چک برگشتی، دیرکرد، نسبت قسط به درآمد، وثیقه ...) ساختیم و بخشی از
تصادفی‌بودن زندگی را با یک «رفتار پنهان» که مدل نمی‌بیند وارد کردیم تا دقت ۱۰۰٪ نشود.

اجرا:  python make_dataset.py            ->  data/loan_iran.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from schema import CATEGORIES, NUMERIC, add_derived

ROWS = 40000
SEED = 2026
TARGET_RATE = 0.23   # نرخ تخلف دلخواه؛ عرض از مبدأ خودکار تنظیم می‌شود
SHARPNESS = 1.1      # هر چه بزرگ‌تر، داده کم‌نویزتر و سقف دقت بالاتر


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n=ROWS, seed=SEED, with_truth=False):
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(38, 10, n), 20, 70).round()

    # شغل: بازنشسته‌ها معمولاً بالای ۵۵ سال‌اند
    p_retired = 1 / (1 + np.exp(-(age - 58) / 2.5)) * 0.8
    emp = np.where(
        rng.random(n) < p_retired, "retired",
        rng.choice(["gov_employee", "private_employee", "self_employed", "contractor"], n, p=[0.27, 0.33, 0.25, 0.15]),
    )
    experience = np.clip(age - 22 - rng.uniform(0, 8, n), 0, 42).round()
    experience = np.where(emp == "retired", np.clip(age - 24, 20, 40), experience).round()

    # رفتار پنهان مشتری (صداقت/نظم مالی): مدل آن را نمی‌بیند، فقط اثرش را در دیرکرد و چک برگشتی می‌بیند
    behavior = rng.normal(0, 1, n)

    base = pd.Series(emp).map({"gov_employee": 22, "private_employee": 28, "self_employed": 38, "contractor": 30, "retired": 15}).to_numpy()
    sigma = pd.Series(emp).map({"gov_employee": 0.28, "private_employee": 0.35, "self_employed": 0.6, "contractor": 0.45, "retired": 0.3}).to_numpy()
    income = base * (1 + 0.012 * experience) * np.exp(rng.normal(0, sigma))
    income = np.clip(income, 5, 250).round(1)

    active = np.clip(rng.poisson(np.clip(0.55 + 0.25 * (income < 18) + 0.15 * (age > 32) - 0.1 * behavior, 0.05, None)), 0, 8)
    installments = np.array([(income[i] * rng.uniform(0.04, 0.13, active[i])).sum() for i in range(n)]).round(1)
    installments = np.minimum(installments, income * 0.7)
    debt = installments * rng.uniform(10, 36, n) + np.where(active == 0, rng.exponential(4, n), 0)
    debt = np.clip(debt, 0, 3000).round(0)

    balance = np.clip(income * np.exp(rng.normal(0.15, 0.9, n)) + 6 * behavior, 0.2, 1000).round(1)
    history = np.clip(rng.gamma(2.2, 2.6, n), 0, age - 18).round()

    late = np.clip(rng.poisson(np.exp(-0.75 + 0.8 * -behavior) * 0.9), 0, 12)
    bounced = np.clip(rng.poisson(np.exp(-2.0 + 0.9 * -behavior + 0.25 * (emp == "self_employed"))), 0, 5)
    score = 610 + 62 * behavior - 17 * late - 38 * bounced + 4.5 * np.minimum(history, 15) - 22 * (installments / income > 0.5) + rng.normal(0, 38, n)
    score = np.clip(score, 300, 900).round()
    dependents = np.clip(rng.poisson(np.where(age < 28, 0.3, 1.2), n), 0, 6)

    # هدف وام
    p_marriage = np.where(age < 34, 0.28, 0.05)
    probs = np.array([p_marriage, np.full(n, 0.14), np.full(n, 0.18), 0.12 + 0.12 * (emp == "self_employed"), np.full(n, 0.07),
                      np.full(n, 0.07) + 0.05 * (age > 50), np.full(n, 0.14)]).T
    probs = probs / probs.sum(1, keepdims=True)
    purpose = np.array(CATEGORIES["loan_purpose"])[(probs.cumsum(1) < rng.random((n, 1))).sum(1)]
    median_loan = pd.Series(purpose).map({"marriage": 220, "housing": 450, "car": 600, "business": 700, "education": 120, "medical": 90, "consumer": 60}).to_numpy()
    loan = median_loan * (income / 28) ** 0.35 * np.exp(rng.normal(0, 0.5, n))
    loan = np.clip(loan, 10, 3000)
    loan = np.where(loan > 100, (loan / 10).round() * 10, loan.round()).astype(float)

    terms = np.array([6, 12, 18, 24, 36, 48, 60, 72, 84])
    want = 8 + 13 * np.log(loan / 25) + rng.normal(0, 6, n)
    term = terms[np.abs(want[:, None] - terms[None, :]).argmin(1)].astype(float)

    contribution = np.where(np.isin(purpose, ["car", "housing", "business"]), rng.uniform(10, 55, n), rng.uniform(0, 25, n)).round()

    # وثیقه: کارمند دولت بیشتر کسر از حقوق دارد، وام بزرگ بیشتر سند ملک
    big = loan > 700
    w = np.array([
        np.where(emp == "gov_employee", 0.45, 0.05),
        np.full(n, 0.25),
        np.where(big, 0.08, 0.30),
        np.where(big, 0.40, 0.08),
        np.full(n, 0.06),
        np.full(n, 0.07),
    ]).T
    w = w / w.sum(1, keepdims=True)
    collateral = np.array(CATEGORIES["collateral_type"])[(w.cumsum(1) < rng.random((n, 1))).sum(1)]

    df = pd.DataFrame({
        "age": age, "work_experience_years": experience, "monthly_income": income, "account_balance": balance,
        "existing_debt": debt, "existing_installments": installments, "active_loans": active, "credit_history_years": history,
        "credit_score": score, "late_payments_12m": late, "bounced_cheques_3y": bounced, "dependents": dependents,
        "loan_amount": loan, "loan_term_months": term, "own_contribution_pct": contribution,
        "employment_type": emp, "loan_purpose": purpose, "collateral_type": collateral,
    })

    # احتمال واقعی تخلف (منطق بانکی). هر ستون ورودی یک اثر منطقی و قابل‌دیدن دارد:
    # عددها به «لگیت» (log-odds) اضافه می‌شوند؛ مثبت یعنی ریسک بیشتر.
    d = add_derived(df)
    z0 = (
        - 1.05 * behavior                                                 # رفتار پنهان (مدل نمی‌بیند)
        + 1.1 * (bounced >= 1) + 0.55 * np.minimum(bounced, 4)            # چک برگشتی
        + 0.30 * np.minimum(late, 8)                                      # دیرکرد
        - 0.0035 * (score - 600)                                          # امتیاز اعتباری
        + 1.4 * d["total_burden"] + 3.4 * np.maximum(0, d["total_burden"] - 0.45)   # بار اقساط
        + 1.6 * np.maximum(0, d["installment_to_income"] - 0.30)
        + 0.8 * d["debt_to_income"]                                       # بدهی نسبت به درآمد سالانه
        - 0.35 * np.log(income / 30)                                      # درآمد بالاتر کمی امن‌تر
        - 0.065 * np.minimum(experience, 25)                              # سابقه کار
        + 0.9 * np.exp(-(age - 20) / 7) + 0.3 * (age > 62)                # جوانی و سن بالا
        + 0.28 * dependents                                               # افراد تحت تکفل
        + 0.50 * np.minimum(active, 5)                                    # وام‌های فعال
        - 0.35 * np.log1p(balance / d["installment"].clip(lower=0.1))     # موجودی نسبت به قسط
        - 0.12 * np.minimum(history, 15)                                  # سابقه اعتباری
        - 0.035 * contribution                                            # سهم آورده
        + 0.010 * term                                                    # مدت بازپرداخت
        + pd.Series(emp).map({"gov_employee": -0.7, "private_employee": 0.0, "self_employed": 0.5, "contractor": 0.4, "retired": 0.15}).to_numpy()
        + pd.Series(purpose).map({"marriage": -0.35, "housing": -0.2, "car": 0.0, "business": 0.55, "education": -0.15, "medical": 0.15, "consumer": 0.45}).to_numpy()
        + pd.Series(collateral).map({"salary_deduction": -1.1, "guarantor": -0.2, "promissory_note": 0.45, "property_deed": -0.8, "bank_deposit": -1.4, "vehicle_pledge": -0.35}).to_numpy()
    ).to_numpy()
    # عرض از مبدأ را خودکار پیدا می‌کنیم تا نرخ تخلف دقیقاً حدود ۲۳٪ شود
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(SHARPNESS * (z0 + mid)).mean() > TARGET_RATE:
            hi = mid
        else:
            lo = mid
    prob = sigmoid(SHARPNESS * (z0 + (lo + hi) / 2))
    default = (rng.random(n) < prob).astype(int)
    df[TARGET] = default

    # خانه‌های خالی تصادفی (در داده واقعی همیشه هست؛ مدل با میانه/پرتکرارترین مقدار پر می‌کند)
    for column, share in {"credit_score": 0.02, "account_balance": 0.015, "work_experience_years": 0.01,
                          "credit_history_years": 0.015, "existing_debt": 0.01, "employment_type": 0.008}.items():
        df.loc[rng.random(n) < share, column] = np.nan
    return (df, prob) if with_truth else df


TARGET = "default"

if __name__ == "__main__":
    df, prob = generate(with_truth=True)
    df.to_csv("data/loan_iran.csv", index=False)
    print("rows", len(df), "default rate", round(df[TARGET].mean(), 4))
    bayes = round(float(np.maximum(prob, 1 - prob).mean()), 4)
    print("Bayes-optimal accuracy (سقف نظری دقت):", bayes)
    # سقف نظری دقت را کنار داده ذخیره می‌کنیم تا train.py در صفحه آموزش نشان دهد
    import json
    (Path(__file__).parent / "data" / "meta.json").write_text(json.dumps({"bayes_accuracy": bayes, "rows": int(len(df)), "default_rate": round(float(df["default"].mean()), 4)}), encoding="utf-8")
    print(df.describe().T[["min", "50%", "max"]].round(1).to_string())
    print("missing cells:", int(df.isna().sum().sum()))
