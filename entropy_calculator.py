import math
from collections import Counter
import numpy as np


class EntropyCalculator:
    def __init__(self):
        pass

    def safe_log2(self, x):
        """Безопасное вычисление логарифма с проверкой на положительность"""
        if x <= 0:
            return 0
        return math.log(x)

    def calculate_conditional_entropy(self, freq_A, freq_B, text_A, text_B, alphabet_A, alphabet_B):
        """
        Вычисляет условную энтропию H(A|B) для двух текстов на разных языках
        """
        # Создаем совместное распределение только для символов из алфавитов
        joint_freq = Counter()
        min_len = min(len(text_A), len(text_B))

        valid_pairs = 0
        for i in range(min_len):
            char_a = text_A[i]
            char_b = text_B[i]
            if char_a in alphabet_A and char_b in alphabet_B:
                joint_freq[(char_a, char_b)] += 1
                valid_pairs += 1

        if valid_pairs == 0:
            return 0

        # Нормализуем
        for pair in joint_freq:
            joint_freq[pair] /= valid_pairs

        # Вычисляем H(A|B)
        H_AB = 0
        for char_b in alphabet_B:
            p_b = freq_B.get(char_b, 0)
            if p_b <= 1e-12:  # Избегаем деления на очень маленькие числа
                continue

            for char_a in alphabet_A:
                p_ab = joint_freq.get((char_a, char_b), 0)
                if p_ab <= 1e-12:
                    continue

                conditional_prob = p_ab / p_b
                if conditional_prob > 1e-12:
                    log_term = self.safe_log2(conditional_prob)
                    H_AB += p_ab * log_term

        return -H_AB if H_AB < 0 else 0

    def calculate_joint_entropy(self, freq_A, freq_B, text_A, text_B, alphabet_A, alphabet_B):
        """
        Вычисляет совместную энтропию H(A,B) для двух текстов на разных языках
        """
        joint_freq = Counter()
        min_len = min(len(text_A), len(text_B))

        valid_pairs = 0
        for i in range(min_len):
            char_a = text_A[i]
            char_b = text_B[i]
            if char_a in alphabet_A and char_b in alphabet_B:
                joint_freq[(char_a, char_b)] += 1
                valid_pairs += 1

        if valid_pairs == 0:
            return 0

        H_joint = 0
        for count in joint_freq.values():
            p = count / valid_pairs
            if p > 1e-12:
                H_joint -= p * self.safe_log2(p)

        return H_joint

    def calculate_cross_entropy(self, freq_A, freq_B, alphabet_A, alphabet_B):
        """
        Вычисляет перекрестную энтропию между двумя распределениями разных алфавитов
        """
        H_cross = 0
        # Используем объединенный алфавит для сравнения
        combined_alphabet = set(alphabet_A) | set(alphabet_B)
        total_chars = len(combined_alphabet)

        # Создаем равномерное распределение для отсутствующих символов
        uniform_prob = 1e-12  # Очень маленькая вероятность вместо нуля

        for char in combined_alphabet:
            p_A = freq_A.get(char, uniform_prob)
            p_B = max(freq_B.get(char, uniform_prob), uniform_prob)

            # Добавляем небольшую эпсилон-составляющую чтобы избежать log(0)
            p_A_safe = max(p_A, 1e-12)
            p_B_safe = max(p_B, 1e-12)

            H_cross += p_A_safe * self.safe_log2(p_B_safe)

        return -H_cross

    def calculate_mutual_information(self, freq_A, freq_B, text_A, text_B, alphabet_A, alphabet_B):
        """
        Вычисляет взаимную информацию между двумя текстами
        """
        try:
            H_A = self._calculate_single_entropy(freq_A)
            H_B = self._calculate_single_entropy(freq_B)
            H_joint = self.calculate_joint_entropy(freq_A, freq_B, text_A, text_B, alphabet_A, alphabet_B)

            mutual_info = H_A + H_B - H_joint
            return max(mutual_info, 0)  # Взаимная информация не может быть отрицательной
        except:
            return 0

    def _calculate_single_entropy(self, frequency_dict):
        """Вычисляет энтропию для одного распределения"""
        H = 0
        for p in frequency_dict.values():
            if p > 1e-12:
                H -= p * self.safe_log2(p)
        return H

    def calculate_language_comparison_metrics(self, freq_russian, freq_english, text_rus, text_eng):
        """
        Специальная функция для сравнения русского и английского текстов
        """
        # Определяем алфавиты
        russian_alphabet = 'абвгдежзийклмнопрстуфхцчшщъыьэюя'
        english_alphabet = 'abcdefghiklmnopqrstuvwxyz'

        metrics = {}

        try:
            # Базовые энтропии
            metrics['H_russian'] = self._calculate_single_entropy(freq_russian)
            metrics['H_english'] = self._calculate_single_entropy(freq_english)

            # Условные энтропии
            metrics['H_rus_given_eng'] = self.calculate_conditional_entropy(
                freq_russian, freq_english, text_rus, text_eng,
                russian_alphabet, english_alphabet
            )
            metrics['H_eng_given_rus'] = self.calculate_conditional_entropy(
                freq_english, freq_russian, text_eng, text_rus,
                english_alphabet, russian_alphabet
            )

            # Совместная энтропия
            metrics['H_joint'] = self.calculate_joint_entropy(
                freq_russian, freq_english, text_rus, text_eng,
                russian_alphabet, english_alphabet
            )

            # Взаимная информация
            metrics['mutual_info'] = self.calculate_mutual_information(
                freq_russian, freq_english, text_rus, text_eng,
                russian_alphabet, english_alphabet
            )

            # Энтропийное расстояние
            metrics['entropy_distance'] = metrics.get('H_rus_given_eng', 0) + metrics.get('H_eng_given_rus', 0)

        except Exception as e:
            print(f"Ошибка в calculate_language_comparison_metrics: {e}")
            # Устанавливаем значения по умолчанию в случае ошибки
            metrics.update({
                'H_russian': 0,
                'H_english': 0,
                'H_rus_given_eng': 0,
                'H_eng_given_rus': 0,
                'H_joint': 0,
                'mutual_info': 0,
                'entropy_distance': 0
            })

        return metrics