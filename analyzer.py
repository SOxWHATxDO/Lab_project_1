import math
from collections import Counter
import numpy as np


class FrequencyAnalyzer:
    def __init__(self, alphabet_type='russian'):
        self.alphabet = self._define_alphabet(alphabet_type)
        self.char_frequency = None
        self.bigram_frequency = None
        self.conditional_probs = None

    def _define_alphabet(self, alphabet_type):
        if alphabet_type == 'russian':
            # 32 буквы без пробела
            return 'абвгдежзийклмнопрстуфхцчшщъыьэюя'
        elif alphabet_type == 'english':
            # 25 букв без пробела (латиница, без j)
            return 'abcdefghiklmnopqrstuvwxyz'  # исключаем j
        else:
            raise ValueError("Поддерживаемые алфавиты: 'russian', 'english'")

    def analyze_text(self, text):
        # Предобработка текста
        cleaned_text = self._preprocess_text(text)

        if len(cleaned_text) < 10:
            raise ValueError("Текст слишком короткий для анализа")

        # Анализ одиночных символов
        self.char_frequency = self._calculate_char_frequency(cleaned_text)

        # Анализ биграмм
        self.bigram_frequency = self._calculate_bigram_frequency(cleaned_text)

        # Условные вероятности
        self.conditional_probs = self._calculate_conditional_probabilities()

        # Энтропии
        entropy_results = self._calculate_entropies()

        return {
            'char_frequency': self.char_frequency,
            'bigram_frequency': self.bigram_frequency,
            'conditional_probs': self.conditional_probs,
            'entropy': entropy_results,
            'alphabet': self.alphabet
        }

    def _preprocess_text(self, text):
        # Приведение к нижнему регистру
        text = text.lower()

        # Оставляем только символы из алфавита
        cleaned = ''.join(char for char in text if char in self.alphabet)

        return cleaned

    def _calculate_char_frequency(self, text):
        total_chars = len(text)
        if total_chars == 0:
            return {char: 0 for char in self.alphabet}

        # Используем Counter для эффективного подсчета
        counter = Counter(text)

        # Нормализуем и создаем полный словарь для алфавита
        freq = {}
        for char in self.alphabet:
            freq[char] = counter.get(char, 0) / total_chars

        return freq

    def _calculate_bigram_frequency(self, text):
        if len(text) < 2:
            return {}

        bigram_counts = Counter()
        total_bigrams = 0

        # Подсчет биграмм с перекрытием
        for i in range(len(text) - 1):
            bigram = text[i:i + 2]
            if all(char in self.alphabet for char in bigram):
                bigram_counts[bigram] += 1
                total_bigrams += 1

        # Нормализация
        bigram_freq = {}
        for bigram in bigram_counts:
            bigram_freq[bigram] = bigram_counts[bigram] / total_bigrams

        return bigram_freq

    def _calculate_conditional_probabilities(self):
        conditional_probs = {}

        for char_i in self.alphabet:
            conditional_probs[char_i] = {}
            p_i = self.char_frequency[char_i]

            for char_j in self.alphabet:
                bigram = char_i + char_j
                joint_prob = self.bigram_frequency.get(bigram, 0)

                if p_i > 0:
                    conditional_probs[char_i][char_j] = joint_prob / p_i
                else:
                    conditional_probs[char_i][char_j] = 0

        return conditional_probs

    def _calculate_entropies(self):
        # Энтропия источника H(A)
        H_A = 0
        for p in self.char_frequency.values():
            if p > 0:
                H_A -= p * math.log2(p)

        # Марковская энтропия 1-го порядка H(A|A)
        H_AA = 0
        for char_i in self.alphabet:
            p_i = self.char_frequency[char_i]
            for char_j in self.alphabet:
                p_cond = self.conditional_probs[char_i][char_j]
                if p_cond > 0:
                    H_AA += p_i * p_cond * math.log2(p_cond)

        H_AA = -H_AA if H_AA != 0 else 0

        return {
            'H_A': H_A,
            'H_AA': H_AA
        }