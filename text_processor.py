import os
import re
from langdetect import detect, DetectorFactory

# Для воспроизводимости результатов
DetectorFactory.seed = 0


class TextProcessor:
    def __init__(self):
        self.supported_extensions = {'.txt'}

    def load_texts(self, input_path, min_length=200):
        """Загрузка текстов из файла или папки"""
        texts = []

        if os.path.isfile(input_path):
            texts.extend(self._process_file(input_path, min_length))
        elif os.path.isdir(input_path):
            for filename in os.listdir(input_path):
                file_path = os.path.join(input_path, filename)
                if os.path.isfile(file_path) and any(file_path.endswith(ext) for ext in self.supported_extensions):
                    texts.extend(self._process_file(file_path, min_length))

        return texts

    def _process_file(self, file_path, min_length):
        """Обработка отдельного файла"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()

            if len(content) >= min_length:
                # Определение языка
                language = self._detect_language(content)
                filename = os.path.basename(file_path)
                return [(content, filename, language)]
            else:
                print(f"Текст в файле {file_path} слишком короткий ({len(content)} символов)")

        except UnicodeDecodeError:
            # Попробуем другие кодировки
            try:
                with open(file_path, 'r', encoding='cp1251') as f:
                    content = f.read().strip()
                if len(content) >= min_length:
                    language = self._detect_language(content)
                    filename = os.path.basename(file_path)
                    return [(content, filename, language)]
            except:
                print(f"Не удалось декодировать файл: {file_path}")

        except Exception as e:
            print(f"Ошибка обработки файла {file_path}: {e}")

        return []

    def _detect_language(self, text):
        """Автоматическое определение языка текста"""
        try:
            # Берем sample для ускорения
            sample = text[:1000]
            # Убираем специальные символы для лучшего определения
            sample_clean = re.sub(r'[^\w\s]', '', sample)
            lang = detect(sample_clean)
            return 'russian' if lang == 'ru' else 'english'
        except Exception as e:
            print(f"Ошибка определения языка: {e}")
            # Эвристика: если есть кириллические символы - русский, иначе английский
            if any('а' <= char <= 'я' for char in text.lower()):
                return 'russian'
            else:
                return 'english'