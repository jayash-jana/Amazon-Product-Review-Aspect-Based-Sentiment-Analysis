import os
import pandas as pd
from bertopic import BERTopic


def train_topic_model():

    print("Loading cleaned dataset...")

    # Load cleaned dataset
    df = pd.read_csv(
        os.path.join(
            os.path.dirname(__file__),
            '..',
            'data',
            'cleaned_reviews.csv'
        )
    )

    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    # Remove empty rows
    df.dropna(subset=['Cleaned_Text'], inplace=True)

    df = df[df['Cleaned_Text'].str.strip() != '']

    print("\nAfter removing empty text:")
    print(df.shape)

    # Convert reviews into list
    documents = df['Cleaned_Text'].tolist()

    print("\nSample Documents:")
    print(documents[:5])

    print("\nTraining BERTopic Model...")

    # Create BERTopic model
    topic_model = BERTopic(verbose=True)

    # Train model
    topics, probs = topic_model.fit_transform(documents)

    # Add topic column
    df['Topic'] = topics

    print("\nTopics Assigned Successfully!")

    print(df[['Cleaned_Text', 'Topic']].head())

    # Save topic results
    df.to_csv(
        os.path.join(
            os.path.dirname(__file__),
            '..',
            'outputs',
            'topic_results.csv'
        ),
        index=False
    )

    print("\nSaved topic_results.csv")

    # Save topic bar chart visualization
    topic_model.visualize_barchart().write_html(
        os.path.join(
            os.path.dirname(__file__),
            '..',
            'outputs',
            'topic_barchart.html'
        )
    )

    # Save topic visualization
    topic_model.visualize_topics().write_html(
        os.path.join(
            os.path.dirname(__file__),
            '..',
            'outputs',
            'topic_visualization.html'
        )
    )

    print("\nVisualizations Saved!")

    return topic_model, df


if __name__ == "__main__":

    train_topic_model()