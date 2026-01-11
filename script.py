import numpy as np
import pandas as pd
from collections import Counter

# Завантаження датасету
data = pd.read_csv('iris.csv', header=None)

print("=" * 80)
print("ЗАВДАННЯ 1: Видалення таргет-колонки")
print("=" * 80)
# Таргет знаходиться в останній колонці (індекс 4)
target = data.iloc[:, 4]
print(f"Таргет колонка (перші 5 значень): {target.head().tolist()}")
# Видаляємо колонку за індексом
data_without_target = data.drop(data.columns[4], axis=1)
print(f"Форма датасету після видалення таргету: {data_without_target.shape}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 2: Перетворення в 2D масив NumPy")
print("=" * 80)
array_2d = data_without_target.to_numpy()
print(f"Тип даних: {type(array_2d)}")
print(f"Форма масиву: {array_2d.shape}")
print(f"Перші 5 рядків:\n{array_2d[:5]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 3: Статистика для 1-ї колонки")
print("=" * 80)
column_1 = array_2d[:, 0]
mean_col1 = np.mean(column_1)
median_col1 = np.median(column_1)
std_col1 = np.std(column_1)
print(f"Mean (середнє): {mean_col1:.4f}")
print(f"Median (медіана): {median_col1:.4f}")
print(f"Standard Deviation (стандартне відхилення): {std_col1:.4f}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 4: Вставка 20 значень np.nan на унікальні позиції")
print("=" * 80)
# Створюємо копію масиву для роботи
array_with_nan = array_2d.copy().astype(float)

# Генеруємо 20 унікальних випадкових позицій
total_elements = array_with_nan.size
random_positions = np.random.choice(total_elements, size=20, replace=False)
print(f"Випадкові позиції (плоскі індекси): {sorted(random_positions)}")

# Конвертуємо плоскі індекси в 2D координати та вставляємо np.nan
for pos in random_positions:
    row = pos // array_with_nan.shape[1]
    col = pos % array_with_nan.shape[1]
    array_with_nan[row, col] = np.nan

print(f"Кількість np.nan в масиві: {np.sum(np.isnan(array_with_nan))}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 5: Знайти позиції np.nan в 1-й колонці")
print("=" * 80)
nan_positions_col1 = np.where(np.isnan(array_with_nan[:, 0]))[0]
print(f"Позиції np.nan в 1-й колонці: {nan_positions_col1}")
print(f"Кількість np.nan в 1-й колонці: {len(nan_positions_col1)}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 6: Фільтрація масиву за умовою")
print("=" * 80)
# Умова: значення в 3-й колонці > 1.5 та значення в 1-й колонці < 5.0
# Враховуємо np.nan значення
condition = (array_with_nan[:, 2] > 1.5) & (array_with_nan[:, 0] < 5.0)
filtered_array = array_with_nan[condition]
print(f"Форма відфільтрованого масиву: {filtered_array.shape}")
print(f"Перші 5 рядків відфільтрованого масиву:\n{filtered_array[:5]}")
print(f"Кількість рядків, що відповідають умові: {filtered_array.shape[0]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 7: Заміна np.nan на 0")
print("=" * 80)
print(f"Кількість np.nan до заміни: {np.sum(np.isnan(array_with_nan))}")
array_with_nan[np.isnan(array_with_nan)] = 0
print(f"Кількість np.nan після заміни: {np.sum(np.isnan(array_with_nan))}")
print(f"Перші 5 рядків після заміни:\n{array_with_nan[:5]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 8: Унікальні значення та їх кількість")
print("=" * 80)
unique_values, counts = np.unique(array_with_nan, return_counts=True)
print(f"Загальна кількість унікальних значень: {len(unique_values)}")
print(f"\nПерші 15 унікальних значень та їх кількість:")
for i in range(min(15, len(unique_values))):
    print(f"  Значення: {unique_values[i]:.1f}, Кількість: {counts[i]}")
print(f"...")
print(f"Останні 5 унікальних значень та їх кількість:")
for i in range(max(0, len(unique_values)-5), len(unique_values)):
    print(f"  Значення: {unique_values[i]:.1f}, Кількість: {counts[i]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 9: Розбиття масиву по вертикалі на 2 рівні частини")
print("=" * 80)
# Розбиваємо масив на 2 частини по колонках (по 4 колонки в кожній)
split_arrays = np.hsplit(array_with_nan, 2)
array_part1 = split_arrays[0]
array_part2 = split_arrays[1]
print(f"Форма 1-ї частини: {array_part1.shape}")
print(f"Форма 2-ї частини: {array_part2.shape}")
print(f"Перші 3 рядки 1-ї частини:\n{array_part1[:3]}")
print(f"Перші 3 рядки 2-ї частини:\n{array_part2[:3]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 10: Сортування обох масивів по 1-й колонці")
print("=" * 80)
# Сортуємо 1-й масив за зростанням по 1-й колонці
sorted_part1 = array_part1[array_part1[:, 0].argsort()]
print(f"1-й масив (відсортований за зростанням):")
print(f"  Перші 5 рядків:\n{sorted_part1[:5]}")
print(f"  Останні 5 рядків:\n{sorted_part1[-5:]}")

# Сортуємо 2-й масив за спаданням по 1-й колонці
sorted_part2 = array_part2[array_part2[:, 0].argsort()[::-1]]
print(f"\n2-й масив (відсортований за спаданням):")
print(f"  Перші 5 рядків:\n{sorted_part2[:5]}")
print(f"  Останні 5 рядків:\n{sorted_part2[-5:]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 11: З'єднання масивів в одне ціле")
print("=" * 80)
combined_array = np.hstack([sorted_part1, sorted_part2])
print(f"Форма об'єднаного масиву: {combined_array.shape}")
print(f"Перші 5 рядків об'єднаного масиву:\n{combined_array[:5]}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 12: Найбільш часто повторюване значення")
print("=" * 80)
flat_array = combined_array.flatten()
counter = Counter(flat_array)
most_common = counter.most_common(1)[0]
print(f"Найбільш часто повторюване значення: {most_common[0]:.1f}")
print(f"Кількість повторень: {most_common[1]}")
print(f"\nТоп-5 найчастіших значень:")
for value, count in counter.most_common(5):
    print(f"  Значення: {value:.1f}, Кількість: {count}")

print("\n" + "=" * 80)
print("ЗАВДАННЯ 13-14: Функція для трансформації колонки")
print("=" * 80)

def transform_column(column):
    """
    Множить значення менші за середнє на 2,
    ділить інші значення на 4.
    """
    column_copy = column.copy()
    mean_value = np.mean(column_copy)
    
    # Значення менші за середнє множимо на 2
    column_copy[column_copy < mean_value] *= 2
    
    # Значення >= середнього ділимо на 4
    column_copy[column_copy >= mean_value] /= 4
    
    return column_copy

# Застосовуємо функцію до 3-ї колонки об'єднаного масиву
print(f"3-тя колонка до трансформації (перші 10 значень):")
print(combined_array[:10, 2])
print(f"Середнє значення 3-ї колонки: {np.mean(combined_array[:, 2]):.4f}")

transformed_column_3 = transform_column(combined_array[:, 2])
print(f"\n3-тя колонка після трансформації (перші 10 значень):")
print(transformed_column_3[:10])
print(f"Середнє значення після трансформації: {np.mean(transformed_column_3):.4f}")

# Оновлюємо масив з трансформованою колонкою
combined_array[:, 2] = transformed_column_3

print("\n" + "=" * 80)
print("ЗАВЕРШЕННЯ РОБОТИ")
print("=" * 80)
print("Всі завдання виконано успішно!")
print(f"Фінальна форма масиву: {combined_array.shape}")