import matplotlib.pyplot as plt

labels = ["Typical", "Athletic", "Diver"]
accuracy_before = [0.80, 0.79, 0.78]
accuracy_after = [0.80, 0.86, 0.89]

x = range(len(labels))

plt.bar(x, accuracy_before, width=0.4, label="Before Model Swap")
plt.bar([i + 0.4 for i in x], accuracy_after, width=0.4, label="After Model Swap")

plt.xticks([i + 0.2 for i in x], labels)
plt.xlabel("User Type")
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison Before and After Model Adaptation")
plt.legend()
plt.tight_layout()
plt.show()