import sqlite3

DATABASE = "prediction_history.db"

def create_database():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nitrogen REAL,
        phosphorus REAL,
        potassium REAL,
        temperature REAL,
        humidity REAL,
        ph REAL,
        rainfall REAL,
        crop TEXT
    )
    """)

    conn.commit()
    conn.close()


def save_prediction(N, P, K, temperature, humidity, ph, rainfall, crop):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO predictions
    (nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, crop)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (N, P, K, temperature, humidity, ph, rainfall, crop))

    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM predictions ORDER BY id DESC")

    rows = cursor.fetchall()

    conn.close()

    return rows


def total_predictions():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM predictions")

    total = cursor.fetchone()[0]

    conn.close()

    return total