"""
Setup script for the Student Performance analysis project.

Steps performed:
1. Generate synthetic student data with engineered features.
2. Persist the dataset to an Excel workbook (`student_data.xlsx`).
3. Connect to a MySQL database (mysql.connector + SQLAlchemy).
4. Create the `Students` and `Performance` tables if they do not exist.
5. Load the Excel data into the respective MySQL tables.

Update the `DB_CONFIG` dictionary with your actual MySQL credentials
before running this script.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict

import mysql.connector
import numpy as np
import pandas as pd
from faker import Faker
from mysql.connector import errorcode
from sqlalchemy import create_engine

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_ROWS = 3000
EXCEL_PATH = Path("student_data.xlsx")

DB_CONFIG: Dict[str, str] = {
    "host": "localhost",
    "user": "root",
    "password": "root123",
    "database": "student_db",
}

# -----------------------------------------------------------------------------
# Data generation helpers
# -----------------------------------------------------------------------------


def generate_student_dataframe(num_rows: int) -> pd.DataFrame:
    """Create a synthetic student dataset with engineered targets."""
    faker = Faker()
    Faker.seed(42)
    random.seed(42)
    np.random.seed(42)

    student_ids = range(1, num_rows + 1)
    genders = ["Male", "Female"]

    rows = []
    for student_id in student_ids:
        name = faker.name()
        gender = random.choice(genders)
        age = random.randint(18, 25)
        study_hours = round(random.uniform(0, 20), 2)
        attendance = round(random.uniform(0, 100), 2)
        midterm = round(random.uniform(0, 100), 2)

        # Engineered final score with a weighted combination and noise
        noise = np.random.normal(loc=0, scale=5)
        final_score = (
            0.55 * midterm + 1.8 * study_hours + 0.3 * attendance + noise
        )
        final_score = float(np.clip(final_score, 0, 100))
        pass_status = int(final_score >= 50)

        rows.append(
            {
                "StudentID": student_id,
                "Name": name,
                "Gender": gender,
                "Age": age,
                "StudyHours": study_hours,
                "Attendance": attendance,
                "MidtermScore": midterm,
                "FinalScore": final_score,
                "PassStatus": pass_status,
            }
        )

    df = pd.DataFrame(rows)
    return df


def save_to_excel(df: pd.DataFrame, path: Path) -> None:
    """Persist the DataFrame to an Excel file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=False)
    print(f"[INFO] Dataset saved to {path.resolve()}")


# -----------------------------------------------------------------------------
# Database helpers
# -----------------------------------------------------------------------------


def build_sqlalchemy_url(config: Dict[str, str]) -> str:
    return (
        f"mysql+mysqlconnector://{config['user']}:{config['password']}"
        f"@{config['host']}/{config['database']}"
    )


def create_tables(connection: mysql.connector.MySQLConnection) -> None:
    """Create Students and Performance tables."""
    table_ddl = {
        "Students": """
            CREATE TABLE IF NOT EXISTS Students (
                StudentID INT PRIMARY KEY,
                Name VARCHAR(150) NOT NULL,
                Gender ENUM('Male','Female') NOT NULL,
                Age INT NOT NULL,
                StudyHours FLOAT NOT NULL,
                Attendance FLOAT NOT NULL
            )
        """,
        "Performance": """
            CREATE TABLE IF NOT EXISTS Performance (
                PerformanceID INT AUTO_INCREMENT PRIMARY KEY,
                StudentID INT NOT NULL,
                MidtermScore FLOAT NOT NULL,
                FinalScore FLOAT NOT NULL,
                PassStatus TINYINT NOT NULL,
                CONSTRAINT fk_student
                    FOREIGN KEY (StudentID) REFERENCES Students(StudentID)
                    ON DELETE CASCADE
            )
        """,
    }

    cursor = connection.cursor()
    for name, ddl in table_ddl.items():
        cursor.execute(ddl)
        print(f"[INFO] Ensured table `{name}` exists.")
    cursor.close()
    connection.commit()


def populate_tables(engine_url: str, df: pd.DataFrame) -> None:
    """Insert the dataset rows into the Students and Performance tables."""
    engine = create_engine(engine_url)

    students_df = df[
        ["StudentID", "Name", "Gender", "Age", "StudyHours", "Attendance"]
    ].copy()
    performance_df = df[
        ["StudentID", "MidtermScore", "FinalScore", "PassStatus"]
    ].copy()

    with engine.begin() as conn:
        students_df.to_sql(
            "Students", conn, if_exists="replace", index=False, method="multi"
        )
        performance_df.to_sql(
            "Performance",
            conn,
            if_exists="replace",
            index=False,
            method="multi",
        )
    print("[INFO] Data successfully inserted into MySQL tables.")


# -----------------------------------------------------------------------------
# Main workflow
# -----------------------------------------------------------------------------


def main() -> None:
    df = generate_student_dataframe(DATA_ROWS)
    save_to_excel(df, EXCEL_PATH)

    print("[INFO] Connecting to MySQL ...")
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
    except mysql.connector.Error as err:
        if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
            raise SystemExit(
                "Invalid MySQL credentials. Update DB_CONFIG and retry."
            ) from err
        if err.errno == errorcode.ER_BAD_DB_ERROR:
            raise SystemExit(
                "Database does not exist. Create it and rerun the script."
            ) from err
        raise

    try:
        create_tables(connection)
    finally:
        connection.close()
        print("[INFO] MySQL connection closed after table setup.")

    engine_url = build_sqlalchemy_url(DB_CONFIG)
    excel_df = pd.read_excel(EXCEL_PATH)
    populate_tables(engine_url, excel_df)


if __name__ == "__main__":
    main()


