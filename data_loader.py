
import pandas as pd

def load_dataset():
    df = pd.read_csv("data/college_faq.csv")

    df = df.dropna(subset=["question", "answer"])

    df = df.drop_duplicates(subset=["question"])

    df["text"] = (
        "Category: " + df["category"].astype(str) +
        "\nQuestion: " + df["question"].astype(str) +
        "\nAnswer: " + df["answer"].astype(str)
    )

    return df


if __name__ == "__main__":
    data = load_dataset()

    print("Dataset loaded successfully!")
    print("Total records:", len(data))
    print("\nFirst five records:")
    print(data[["category", "question", "answer"]].head())
