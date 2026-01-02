"""
Utility script that loads the `student_data.xlsx` file into the MySQL
`Students` and `Performance` tables. Run this after you already have an
Excel file prepared (for example, from `setup_database.py`) and want to
re-seed the database without regenerating data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
from sqlalchemy import create_engine, text

EXCEL_PATH = Path("student_data.xlsx")

DB_CONFIG: Dict[str, str] = {
    "host": "localhost",
    "user": "root",
    "password": "root123",
    "database": "student_db",
}


def build_sqlalchemy_url(config: Dict[str, str]) -> str:
    return (
        f"mysql+mysqlconnector://{config['user']}:{config['password']}"
        f"@{config['host']}/{config['database']}"
    )


def truncate_tables(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        conn.execute(text("TRUNCATE TABLE Performance"))
        conn.execute(text("TRUNCATE TABLE Students"))
        conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))


def load_excel() -> pd.DataFrame:
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {EXCEL_PATH}. Generate it first with setup_database.py."
        )
    return pd.read_excel(EXCEL_PATH)


def main() -> None:
    df = load_excel()
    engine = create_engine(build_sqlalchemy_url(DB_CONFIG))

    truncate_tables(engine)

    students_df = df[
        ["StudentID", "Name", "Gender", "Age", "StudyHours", "Attendance"]
    ]
    performance_df = df[
        ["StudentID", "MidtermScore", "FinalScore", "PassStatus"]
    ]

    with engine.begin() as conn:
        students_df.to_sql(
            "Students", conn, if_exists="append", index=False, method="multi"
        )
        performance_df.to_sql(
            "Performance", conn, if_exists="append", index=False, method="multi"
        )
    print("[INFO] Successfully pushed Excel data to MySQL.")


if __name__ == "__main__":
    main()


