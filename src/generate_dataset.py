import numpy as np
import pandas as pd

TOTAL_TRANSACTIONS = 100000
FRAUD_RATIO = 0.03

n_fraud = int(TOTAL_TRANSACTIONS * FRAUD_RATIO)
n_legit = TOTAL_TRANSACTIONS - n_fraud


# -------------------------------
# Legitimate Transactions
# -------------------------------
def generate_legit_transactions(n):

    data = {}

    data["transaction_id"] = [f"TXN{i}" for i in range(n)]
    data["sender_id"] = np.random.randint(10000, 99999, n)
    data["receiver_id"] = np.random.randint(10000, 99999, n)

    # Realistic overlapping distribution
    data["amount"] = np.round(
        np.random.normal(loc=7000, scale=8000, size=n).clip(10, 60000), 2
    )

    data["transaction_type"] = np.random.choice(
        ["P2P", "Merchant"], size=n, p=[0.65, 0.35]
    )

    data["hour_of_day"] = np.random.choice(range(24), size=n)

    data["day_of_week"] = np.random.randint(0, 7, n)
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    # Behavioral overlap
    data["transaction_count_1h"] = np.random.poisson(2, n)
    data["transaction_count_24h"] = np.random.poisson(5, n)

    data["avg_amount_7d"] = np.round(
        np.random.normal(8000, 6000, n).clip(100, 60000), 2
    )

    data["failed_attempts_24h"] = np.random.poisson(1, n)

    data["new_receiver"] = np.random.choice([0, 1], n, p=[0.8, 0.2])
    data["new_device"] = np.random.choice([0, 1], n, p=[0.85, 0.15])
    data["location_change"] = np.random.choice([0, 1], n, p=[0.85, 0.15])

    data["distance_from_last_txn"] = np.random.normal(100, 150, n).clip(0, 1500)

    data["time_since_last_txn"] = np.random.exponential(60, n)

    data["device_type"] = np.random.choice(
        ["Android", "iOS"], n, p=[0.75, 0.25]
    )

    data["is_foreign_ip"] = np.random.choice([0, 1], n, p=[0.9, 0.1])
    data["ip_risk_score"] = np.random.uniform(0.0, 0.7, n)

    data["account_age_days"] = np.random.randint(30, 2500, n)
    data["kyc_verified"] = np.random.choice([0, 1], n, p=[0.1, 0.9])

    data["is_fraud"] = 0

    return pd.DataFrame(data)


# -------------------------------
# Fraud Transactions (Realistic)
# -------------------------------
def generate_fraud_transactions(n):

    data = {}

    fraud_type = np.random.choice(
        ["high", "medium", "smart"],
        size=n,
        p=[0.3, 0.4, 0.3]
    )

    data["transaction_id"] = [f"FRD{i}" for i in range(n)]
    data["sender_id"] = np.random.randint(10000, 99999, n)
    data["receiver_id"] = np.random.randint(10000, 99999, n)

    amounts = []
    hours = []
    txn_1h = []
    txn_24h = []
    failed = []
    new_device = []
    location_change = []
    distance = []
    ip_risk = []
    foreign_ip = []
    account_age = []

    for f in fraud_type:

        if f == "high":
            amounts.append(np.random.normal(50000, 25000))
            hours.append(np.random.choice(range(24)))
            txn_1h.append(np.random.poisson(5))
            txn_24h.append(np.random.poisson(12))
            failed.append(np.random.poisson(3))
            new_device.append(np.random.choice([0,1], p=[0.3,0.7]))
            location_change.append(np.random.choice([0,1], p=[0.3,0.7]))
            distance.append(np.random.normal(600,400))
            ip_risk.append(np.random.uniform(0.4,1))
            foreign_ip.append(np.random.choice([0,1], p=[0.4,0.6]))
            account_age.append(np.random.randint(1,800))

        elif f == "medium":
            amounts.append(np.random.normal(20000,15000))
            hours.append(np.random.choice(range(24)))
            txn_1h.append(np.random.poisson(3))
            txn_24h.append(np.random.poisson(7))
            failed.append(np.random.poisson(2))
            new_device.append(np.random.choice([0,1], p=[0.5,0.5]))
            location_change.append(np.random.choice([0,1], p=[0.5,0.5]))
            distance.append(np.random.normal(300,250))
            ip_risk.append(np.random.uniform(0.3,0.9))
            foreign_ip.append(np.random.choice([0,1], p=[0.6,0.4]))
            account_age.append(np.random.randint(50,1500))

        else:  # smart fraud
            amounts.append(np.random.normal(6000,6000))
            hours.append(np.random.choice(range(24)))
            txn_1h.append(np.random.poisson(2))
            txn_24h.append(np.random.poisson(4))
            failed.append(np.random.poisson(1))
            new_device.append(np.random.choice([0,1], p=[0.6,0.4]))
            location_change.append(np.random.choice([0,1], p=[0.6,0.4]))
            distance.append(np.random.normal(200,200))
            ip_risk.append(np.random.uniform(0.2,0.8))
            foreign_ip.append(np.random.choice([0,1], p=[0.8,0.2]))
            account_age.append(np.random.randint(100,2000))

    data["amount"] = np.clip(np.array(amounts), 500, 150000)
    data["transaction_type"] = np.random.choice(["P2P", "Merchant"], n)
    data["hour_of_day"] = hours
    data["day_of_week"] = np.random.randint(0,7,n)
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    data["transaction_count_1h"] = txn_1h
    data["transaction_count_24h"] = txn_24h
    data["avg_amount_7d"] = np.random.normal(15000,10000,n)
    data["failed_attempts_24h"] = failed
    data["new_receiver"] = np.random.choice([0,1], n, p=[0.6,0.4])
    data["new_device"] = new_device
    data["location_change"] = location_change
    data["distance_from_last_txn"] = np.clip(distance,0,2000)
    data["time_since_last_txn"] = np.random.exponential(30,n)

    data["device_type"] = np.random.choice(["Android","iOS"], n)
    data["is_foreign_ip"] = foreign_ip
    data["ip_risk_score"] = ip_risk
    data["account_age_days"] = account_age
    data["kyc_verified"] = np.random.choice([0,1], n, p=[0.4,0.6])

    data["is_fraud"] = 1

    return pd.DataFrame(data)


# -------------------------------
# Generate & Save
# -------------------------------
legit_df = generate_legit_transactions(n_legit)
fraud_df = generate_fraud_transactions(n_fraud)

final_df = pd.concat([legit_df, fraud_df])
final_df = final_df.sample(frac=1).reset_index(drop=True)

import os
output_path = os.path.join(os.path.dirname(__file__), "../data/synthetic_upi_fraud_dataset.csv")
final_df.to_csv(output_path, index=False)

print("Realistic Synthetic Dataset Created Successfully!")