import os
import argparse
import json
from analyzer import FrequencyAnalyzer
from text_processor import TextProcessor
from vizualisation import Visualizer
from entropy_calculator import EntropyCalculator


def setup_directories(output_dir):
    """Создание структуры папок для результатов"""
    subdirs = ['histograms', 'tables', 'heatmaps', 'json']
    for subdir in subdirs:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Частотный анализатор текстов')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Путь к файлу или папке с текстами')
    parser.add_argument('--output', '-o', type=str, default='results',
                        help='Папка для сохранения результатов')
    parser.add_argument('--language', '-l', type=str, choices=['russian', 'english', 'auto'],
                        default='auto', help='Язык текста')
    parser.add_argument('--min_length', '-m', type=int, default=200,
                        help='Минимальная длина текста для анализа')

    args = parser.parse_args()

    # Создание структуры папок
    setup_directories(args.output)

    # Обработка входных данных
    text_processor = TextProcessor()
    texts = text_processor.load_texts(args.input, args.min_length)

    if not texts:
        print("Не найдено подходящих текстов для анализа")
        return

    print(f"Найдено текстов для анализа: {len(texts)}")

    results = []
    cleaned_texts = []  # Сохраняем очищенные тексты для парного анализа

    for i, (text, filename, detected_lang) in enumerate(texts):
        # Определение языка
        language = args.language if args.language != 'auto' else detected_lang

        print(f"\nАнализ текста {i + 1}: {filename}")
        print(f"Язык: {language}, Длина: {len(text)} символов")

        try:
            # Создание анализатора
            analyzer = FrequencyAnalyzer(language)

            # Анализ текста
            analysis_result = analyzer.analyze_text(text)
            cleaned_text = analyzer._preprocess_text(text)
            cleaned_texts.append(cleaned_text)

            # Визуализация результатов
            visualizer = Visualizer()

            # Сохранение гистограммы
            hist_path = os.path.join(args.output, 'histograms', f"histogram_{i + 1}_{filename.replace('.txt', '')}.png")
            visualizer.plot_histogram(analysis_result['char_frequency'],
                                      analyzer.alphabet, hist_path,
                                      title=f'Частотный анализ: {filename}')

            # Сохранение тепловой карты биграмм
            heatmap_path = os.path.join(args.output, 'heatmaps', f"heatmap_{i + 1}_{filename.replace('.txt', '')}.png")
            visualizer.plot_bigram_heatmap(analysis_result['bigram_frequency'],
                                           analyzer.alphabet, heatmap_path)

            # Сохранение таблиц
            tables_path = os.path.join(args.output, 'tables', f"tables_{i + 1}_{filename.replace('.txt', '')}.txt")
            visualizer.save_tables(analysis_result, tables_path)

            # Сохранение в JSON
            json_path = os.path.join(args.output, 'json', f"analysis_{i + 1}_{filename.replace('.txt', '')}.json")
            with open(json_path, 'w', encoding='utf-8') as f:
                # Конвертируем numpy types to native Python types for JSON serialization
                json_data = {
                    'filename': filename,
                    'language': language,
                    'text_length': len(text),
                    'char_frequency': {k: float(v) for k, v in analysis_result['char_frequency'].items()},
                    'bigram_frequency': {k: float(v) for k, v in analysis_result['bigram_frequency'].items()},
                    'entropy': {k: float(v) for k, v in analysis_result['entropy'].items()}
                }
                json.dump(json_data, f, ensure_ascii=False, indent=2)

            # Сохранение результатов для сводного отчета
            result_data = {
                'filename': filename,
                'language': language,
                'text_length': len(text),
                'entropy': analysis_result['entropy'],
                'char_frequency': analysis_result['char_frequency'],
                'bigram_frequency': analysis_result['bigram_frequency'],
                'alphabet': analyzer.alphabet
            }
            results.append(result_data)

            print(f"  Энтропия источника H(A): {analysis_result['entropy']['H_A']:.4f}")
            print(f"  Марковская энтропия H(A|A): {analysis_result['entropy']['H_AA']:.4f}")
            print(f"  Результаты сохранены в:")
            print(f"    - {hist_path}")
            print(f"    - {tables_path}")
            print(f"    - {json_path}")

        except Exception as e:
            print(f"  Ошибка анализа текста {filename}: {e}")
            continue

    # Анализ пар текстов (для условной и совместной энтропии)
    if len(results) >= 2:
        print("\n" + "=" * 60)
        print("АНАЛИЗ ПАР ТЕКСТОВ")
        print("=" * 60)

        entropy_calc = EntropyCalculator()
        pair_results = []

        # Анализ разных комбинаций пар (включая разные языки)
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                print(f"\nПара: {results[i]['filename']} (A) и {results[j]['filename']} (B)")
                print(f"Языки: {results[i]['language']} и {results[j]['language']}")

                try:
                    # Условная и совместная энтропия для любых языков
                    H_AB = entropy_calc.calculate_conditional_entropy(
                        results[i]['char_frequency'],
                        results[j]['char_frequency'],
                        cleaned_texts[i],
                        cleaned_texts[j],
                        results[i]['alphabet'],
                        results[j]['alphabet']
                    )

                    H_joint = entropy_calc.calculate_joint_entropy(
                        results[i]['char_frequency'],
                        results[j]['char_frequency'],
                        cleaned_texts[i],
                        cleaned_texts[j],
                        results[i]['alphabet'],
                        results[j]['alphabet']
                    )

                    H_cross = entropy_calc.calculate_cross_entropy(
                        results[i]['char_frequency'],
                        results[j]['char_frequency'],
                        results[i]['alphabet'],
                        results[j]['alphabet']
                    )

                    # Взаимная информация
                    mutual_info = entropy_calc.calculate_mutual_information(
                        results[i]['char_frequency'],
                        results[j]['char_frequency'],
                        cleaned_texts[i],
                        cleaned_texts[j],
                        results[i]['alphabet'],
                        results[j]['alphabet']
                    )

                    print(f"  Условная энтропия H(A|B): {H_AB:.4f}")
                    print(f"  Совместная энтропия H(A,B): {H_joint:.4f}")
                    print(f"  Перекрестная энтропия: {H_cross:.4f}")
                    print(f"  Взаимная информация I(A;B): {mutual_info:.4f}")

                    pair_results.append({
                        'text_A': results[i]['filename'],
                        'text_B': results[j]['filename'],
                        'language_A': results[i]['language'],
                        'language_B': results[j]['language'],
                        'H_AB': H_AB,
                        'H_joint': H_joint,
                        'H_cross': H_cross,
                        'mutual_info': mutual_info
                    })

                except Exception as e:
                    print(f"  Ошибка расчета парной энтропии: {e}")
                    # Добавляем запись с нулевыми значениями в случае ошибки
                    pair_results.append({
                        'text_A': results[i]['filename'],
                        'text_B': results[j]['filename'],
                        'language_A': results[i]['language'],
                        'language_B': results[j]['language'],
                        'H_AB': 0,
                        'H_joint': 0,
                        'H_cross': 0,
                        'mutual_info': 0,
                        'error': str(e)
                    })

        # Сохранение результатов парного анализа
        if pair_results:
            pair_json_path = os.path.join(args.output, 'json', 'pair_analysis.json')
            with open(pair_json_path, 'w', encoding='utf-8') as f:
                json.dump(pair_results, f, ensure_ascii=False, indent=2)
            print(f"\nРезультаты парного анализа сохранены в: {pair_json_path}")

        # Специальный анализ для пар русский-английский
    russian_texts = [(idx, res) for idx, res in enumerate(results) if res['language'] == 'russian']
    english_texts = [(idx, res) for idx, res in enumerate(results) if res['language'] == 'english']

    if russian_texts and english_texts:
        print("\n" + "=" * 60)
        print("СРАВНЕНИЕ РУССКИХ И АНГЛИЙСКИХ ТЕКСТОВ")
        print("=" * 60)

        lang_comparison_results = []

        for rus_idx, rus_result in russian_texts:
            for eng_idx, eng_result in english_texts:
                print(f"\nСравнение: {rus_result['filename']} (рус) vs {eng_result['filename']} (англ)")

                try:
                    lang_metrics = entropy_calc.calculate_language_comparison_metrics(
                        rus_result['char_frequency'],
                        eng_result['char_frequency'],
                        cleaned_texts[rus_idx],
                        cleaned_texts[eng_idx]
                    )

                    print(f"  Энтропия русского текста: {lang_metrics['H_russian']:.4f}")
                    print(f"  Энтропия английского текста: {lang_metrics['H_english']:.4f}")
                    print(f"  Условная H(рус|англ): {lang_metrics['H_rus_given_eng']:.4f}")
                    print(f"  Условная H(англ|рус): {lang_metrics['H_eng_given_rus']:.4f}")
                    print(f"  Совместная H(рус,англ): {lang_metrics['H_joint']:.4f}")
                    print(f"  Взаимная информация: {lang_metrics['mutual_info']:.4f}")
                    print(f"  Энтропийное расстояние: {lang_metrics['entropy_distance']:.4f}")

                    lang_comparison_results.append({
                        'russian_text': rus_result['filename'],
                        'english_text': eng_result['filename'],
                        **lang_metrics
                    })

                except Exception as e:
                    print(f"  Ошибка сравнения языков: {e}")

        # Сохранение результатов сравнения языков
        if lang_comparison_results:
            lang_json_path = os.path.join(args.output, 'json', 'language_comparison.json')
            with open(lang_json_path, 'w', encoding='utf-8') as f:
                json.dump(lang_comparison_results, f, ensure_ascii=False, indent=2)
            print(f"\nРезультаты сравнения языков сохранены в: {lang_json_path}")

    # Сводный отчет
    print("\n" + "=" * 60)
    print("СВОДНЫЙ ОТЧЕТ")
    print("=" * 60)

    summary_path = os.path.join(args.output, 'summary_report.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("СВОДНЫЙ ОТЧЕТ ЧАСТОТНОГО АНАЛИЗА\n")
        f.write("=" * 60 + "\n\n")

        for result in results:
            f.write(f"Файл: {result['filename']}\n")
            f.write(f"Язык: {result['language']}\n")
            f.write(f"Длина текста: {result['text_length']} символов\n")
            f.write(f"Энтропия источника H(A): {result['entropy']['H_A']:.6f}\n")
            f.write(f"Марковская энтропия H(A|A): {result['entropy']['H_AA']:.6f}\n")

            # Информация о самых частых символах
            top_chars = sorted(result['char_frequency'].items(),
                               key=lambda x: x[1], reverse=True)[:5]
            f.write("Топ-5 символов: ")
            f.write(", ".join([f"'{char}': {freq:.4f}" for char, freq in top_chars]))
            f.write("\n" + "-" * 50 + "\n")

    print(f"\nВсе результаты сохранены в папке: {args.output}")
    print(f"Сводный отчет: {summary_path}")
    print("\nСтруктура результатов:")
    print(f"  {args.output}/histograms/    - гистограммы частот символов")
    print(f"  {args.output}/heatmaps/      - тепловые карты биграмм")
    print(f"  {args.output}/tables/        - таблицы вероятностей и энтропий")
    print(f"  {args.output}/json/          - JSON файлы с данными анализа")


def demo_mode():
    """Режим демонстрации на тестовых данных"""
    print("Запуск в демонстрационном режиме...")

    # Тестовые тексты
    test_texts = {
        'russian': """
        По мере развития и усложнения средств, методов и форм автоматизации
        процессов обработки информации повышается зависимость общества от
        степени безопасности используемых им информационных технологий.
        Для обеспечения защиты информации в настоящее время не существует
        какого-то одного технического приема или средства, однако общим в
        решении многих проблем безопасности является использование
        криптографии и криптоподобных преобразований информации. Большинство
        средств зашиты информации базируются на использовании
        криптографических шифров и процедур шифрования - расшифрования.
        """,

        'english': """
        Cryptography is the practice and study of techniques for secure
        communication in the presence of adversarial behavior. Modern
        cryptography exists at the intersection of mathematics, computer
        science, electrical engineering, and communication science.
        Cryptography is about constructing and analyzing protocols that
        prevent third parties or the public from reading private messages.
        """
    }

    output_dir = "demo_results"
    setup_directories(output_dir)

    for lang, text in test_texts.items():
        print(f"\nАнализ {lang} текста:")

        try:
            analyzer = FrequencyAnalyzer(lang)
            result = analyzer.analyze_text(text)

            # Визуализация
            visualizer = Visualizer()
            hist_path = os.path.join(output_dir, 'histograms', f"demo_histogram_{lang}.png")
            visualizer.plot_histogram(result['char_frequency'],
                                      analyzer.alphabet, hist_path,
                                      title=f'Демо: {lang} текст')

            heatmap_path = os.path.join(output_dir, 'heatmaps', f"demo_heatmap_{lang}.png")
            visualizer.plot_bigram_heatmap(result['bigram_frequency'],
                                           analyzer.alphabet, heatmap_path)

            print(f"  Энтропия H(A): {result['entropy']['H_A']:.4f}")
            print(f"  Марковская H(A|A): {result['entropy']['H_AA']:.4f}")
            print(f"  Гистограмма: {hist_path}")
            print(f"  Тепловая карта: {heatmap_path}")

        except Exception as e:
            print(f"  Ошибка: {e}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # Если аргументы не переданы, запускаем демо-режим
        demo_mode()
    else:
        main()