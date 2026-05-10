import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# Sample actual labels
y_true = [
    'Positive',
    'Negative',
    'Positive',
    'Neutral',
    'Negative'
]

# Sample predicted labels
y_pred = [
    'Positive',
    'Negative',
    'Neutral',
    'Neutral',
    'Negative'
]

# Print classification report
print(classification_report(y_true, y_pred))

# Create confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title('Confusion Matrix')

plt.xlabel('Predicted Labels')

plt.ylabel('Actual Labels')

# Save image
plt.savefig('outputs/confusion_matrix.png')

plt.show()

print("confusion_matrix.png saved successfully!")