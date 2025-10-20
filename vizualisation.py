import math

import matplotlib.pyplot as plt
import numpy as np
import os


class Visualizer:
    def __init__(self):
        plt.style.use('default')
        self.colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']

    def plot_histogram(self, char_freq, alphabet, save_path=None, title=None):
        """Построение гистограммы частот символов"""
        plt.figure(figsize=(14, 6))

        chars = list(alphabet)
        frequencies = [char_freq.get(char, 0) for char in chars]

        bars = plt.bar(range(len(chars)), frequencies,
                       color=self.colors[0], edgecolor='black', alpha=0.7)

        plt.title(title or 'Частотный анализ символов', fontsize=14, fontweight='bold')
        plt.xlabel('Символы', fontsize=12)
        plt.ylabel('Вероятность', fontsize=12)
        plt.xticks(range(len(chars)), chars, rotation=45)
        plt.grid(axis='y', alpha=0.3)

        # Добавление значений на столбцы для значимых вероятностей
        for i, (bar, freq) in enumerate(zip(bars, frequencies)):
            if freq > 0.01:
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                         f'{freq:.3f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def plot_bigram_heatmap(self, bigram_freq, alphabet, save_path=None):
        """Построение тепловой карты для биграмм"""
        fig, ax = plt.subplots(figsize=(12, 10))

        # Создаем матрицу 32x32
        matrix = np.zeros((len(alphabet), len(alphabet)))

        for i, char_i in enumerate(alphabet):
            for j, char_j in enumerate(alphabet):
                bigram = char_i + char_j
                matrix[i, j] = bigram_freq.get(bigram, 0)

        # Визуализация
        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

        # Настройки осей
        ax.set_xticks(range(len(alphabet)))
        ax.set_yticks(range(len(alphabet)))
        ax.set_xticklabels(alphabet)
        ax.set_yticklabels(alphabet)
        ax.set_xlabel('Второй символ')
        ax.set_ylabel('Первый символ')
        ax.set_title('Матрица вероятностей биграмм', fontsize=14, fontweight='bold')

        # Цветовая шкала
        plt.colorbar(im, ax=ax, label='Вероятность')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def save_tables(self, analysis_result, file_path):
        """Сохранение таблиц в файл"""
        with open(file_path, 'w', encoding='utf-8') as f:
            # Таблица вероятностей символов
            f.write("ТАБЛИЦА ВЕРОЯТНОСТЕЙ СИМВОЛОВ\n")
            f.write("=" * 50 + "\n")
            f.write(f"{'Символ':<5} {'Вероятность':<12} {'Частота':<10}\n")
            f.write("-" * 50 + "\n")

            total_chars = sum(1 for p in analysis_result['char_frequency'].values() if p > 0)
            for char, prob in sorted(analysis_result['char_frequency'].items(),
                                     key=lambda x: x[1], reverse=True):
                if prob > 0:
                    freq = prob * total_chars
                    f.write(f"{char:<5} {prob:<12.6f} {freq:<10.1f}\n")

            # Таблица биграмм (топ 20)
            f.write("\n\nТАБЛИЦА ВЕРОЯТНОСТЕЙ БИГРАММ (ТОП-20)\n")
            f.write("=" * 50 + "\n")
            f.write(f"{'Биграмма':<8} {'Вероятность':<12}\n")
            f.write("-" * 50 + "\n")

            sorted_bigrams = sorted(analysis_result['bigram_frequency'].items(),
                                    key=lambda x: x[1], reverse=True)[:20]
            for bigram, prob in sorted_bigrams:
                f.write(f"{bigram:<8} {prob:<12.6f}\n")

            # Таблица энтропий
            f.write("\n\nТАБЛИЦА ЭНТРОПИЙ\n")
            f.write("=" * 50 + "\n")
            for key, value in analysis_result['entropy'].items():
                f.write(f"{key}: {value:.6f}\n")

            # Информация об эффективности кодирования
            f.write(
                f"\nЭффективность кодирования: {(1 - analysis_result['entropy']['H_A'] / math.log(len(analysis_result['char_frequency']))):.4f}\n")