# Практические задания по курсу «Нейронные сети»

Тема работы — аудиовизуальное распознавание эмоций. Исходные файлы LaTeX и [инструкция по сборке](reports/LaTeX/README.md) находятся в каталоге [reports/LaTeX](reports/LaTeX/). Из файла [main.tex](reports/LaTeX/main.tex) собирается [сводный отчёт](reports/LaTeX/main.pdf). Для каждого задания предусмотрен отдельный файл от `report01.tex` до `report06.tex`. Готовые отчёты с индивидуальными титульными листами и оглавлениями находятся в [reports/PDF](reports/PDF/).

Китайский перевод доступен в виде [сводного отчёта](reports/LaTeX/main-zh.pdf) и [шести отдельных документов](reports/PDF/中文译本/). В каталоге `results` сохранены таблицы, графики, прогнозы и лучшие веса моделей.

| Задание | Точка входа | Основной результат |
| --- | --- | --- |
| 1. Визуализация | data_visualization_1/dataviz.py | PCA и PyTorch t-SNE для двух представлений ключевых точек |
| 2. Классификация видео | video_feature_classification_2/main.py | Три набора признаков, F1 и матрицы ошибок на кадрах и клипах, клиповое голосование |
| 3. Классификация речи | audio_feature_classification_3/main.py | IS09_emotion и eGeMAPSv01a, F1 и матрицы ошибок на акустических кадрах и клипах |
| 4. CNN для кадров | pytorch_4/VEmotionNet/main.py | Две ResNet18 с MSE, с отражением и без него |
| 5. 3D-CNN | pytorch_5/VEmotionNet/main.py | Пять кадров, шаги 1 и 3 |
| 6. CNN для спектрограмм | pytorch/AEmotionNet/main.py | AudioCNN, среднее и дисперсия по времени, три запуска и контроль без дисперсии |

Сравнение трех наборов видеопризнаков находится в results/task2_video_features в каталогах feature_comparison для RAVDESS и OMG. Обе оценки в задании 3 выполняются методами Accuracy.by_frames и Accuracy.by_clips.

Дополнительная регрессия valence и arousal находится в папках results/task2_video_features/omg/regression и results/task3_audio_features/omg/{IS09_emotion,eGeMAPSv01a}/regression. В каждой папке есть обученная модель, прогнозы по клипам и метрики. Целевая функция задания 4 реализована в pytorch_4/common/losses.py, ее отдельная конфигурация находится в pytorch_4/VEmotionNet/configs/config_resnet18_ccc.yml. Короткий GPU-запуск с CCC проверяет выполнение шагов оптимизации и валидации. Полные результаты задания 4 получены с MSE.

## Проверка сохраненных результатов

Команды рассчитаны на PowerShell в корне распакованного проекта. Проверка результатов и обучение моделей заданий 2 и 6 работают на CPU. Для openSMILE используйте путь без кириллицы и других нелатинских символов.

```powershell
conda create -n xu1 python=3.10 -y
conda activate xu1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B check_submission.py
python -B verify_course_outputs.py --check-only
python -B verify_task2.py --models
```

Для пересчета метрик используются сохраненные прогнозы и эталонные метки. Проверка сохраненных результатов работает и с учебными примерами в my_work/data. Результат проверки находится в results/required/independent_verification.json. Для RAVDESS приведены тестовые оценки. В задании 2 из курсовой валидации OMG выделен 101 тестовый клип из 20 видео, отсутствующих в обучении. Для валидации осталось 125 клипов. Эти данные ранее использовались при анализе валидации, поэтому тест не является официальным слепым тестом. В остальных заданиях сохранена курсовая валидация OMG. Медиаданные независимой тестовой части OMG в учебном архиве отсутствуют. В курсовом разбиении 14 исходных видео встречаются в обеих частях.

## Задания 2 и 6 в составе проекта

Для задания 2 включены полные списки ключевых точек в `my_work/task2/data`. Это отдельный набор для обучения и проверки моделей по лицу. Команда `python -B verify_task2.py --models` проверяет разбиение и повторяет прогнозы семи сохранённых моделей. При 236 признаках Macro-F1 по клипам составляет 0,4455 на тесте RAVDESS и 0,2115 на сформированном тесте OMG. На OMG лучший клиповый результат, 0,2154, получен при 136 признаках.

Для задания 6 используются `pytorch/AEmotionNet`, признаки `my_work/task6/data.npz` и [результаты AudioCNN](results/task6_audio_cnn/metrics.csv). Кэш содержит данные для 1 954 обучающих и 226 валидационных клипов. В `retrained` находятся по три запуска для двух вариантов пулинга, в `sensitivity` — ещё шесть запусков. Итоговая модель усредняет прогнозы трёх сетей с дисперсией, выбранных на эпохах 15, 14 и 13. Средний CCC на валидации равен 0,2379. Показатели отдельных запусков и итоговой модели различаются.

Веса прежней STPNet сохранены для сравнения в `results/task6_audio_stpnet`, старые метрики — в `results/required/task6_stpnet_reference`. Повторные прогнозы на обеих выборках находятся в `results/task6_audio_cnn/reference`. В `results/required/task6` находятся сводка, графики и итоговые прогнозы новой сети.

Из корня проекта можно проверить новую сеть и получить прогноз для одной записи без обучения.

```powershell
python -B pytorch/AEmotionNet/main.py --config=pytorch/AEmotionNet/config.yml --host=server --mode verify
python -B pytorch/AEmotionNet/main.py --mode predict --wav my_work/data/OMGEmotionChallenge/wave/664ea0ccc_25/utterance_576.mp4.wav
```

Команда `--mode verify` не изменяет результаты и кэш признаков. Для сохранения обновлённого протокола после повторного обучения добавьте `--save-verification`. Запускайте проверки без флага `-O`, так как он отключает проверки `assert` в Python.

Для запуска по методическим указаниям перейдите в `pytorch/AEmotionNet` и выполните `python main.py --config=config.yml --host=server`. Основной опыт включает три начальных значения генератора. Для обучения обеих схем пулинга добавьте `--pool both`. Отдельные варианты запускаются с `--variant drop50` и `--variant uniform_sources`. Для построения кэша из полных WAV укажите `--mode prepare --data-root PATH_TO_OMGEmotionChallenge`. Для нового запуска в другом каталоге используйте `--output PATH`.

После обучения в стандартном каталоге выполните из корня `python pytorch/AEmotionNet/summarize.py` и `python pytorch/AEmotionNet/figures.py`. Пересчёт меняет файлы, поэтому проверяйте SHA-256 до запуска. Для обновления текста отчёта сверьте таблицы с полученными результатами.

## Запуск с исходными данными

Каталог my_work/data содержит небольшой пример чтения разметки, кадров и WAV. Для полного обучения по заданиям 1, 3, 4 и 5 замените каталоги Ryerson и OMGEmotionChallenge в my_work/data/ полными наборами. Если есть только шесть предоставленных архивных томов data.part*.rar, уберите каталоги с примерами из my_work/data/, поместите тома в my_work/downloads/ и запустите python prepare_course_data.py. Для задания 3 распакуйте third_party/opensmile-2.3.0.7z в my_work/data/ так, чтобы были доступны каталоги opensmile-2.3.0/bin и opensmile-2.3.0/config.

```powershell
python data_visualization_1/dataviz.py
python video_feature_classification_2/main.py
python audio_feature_classification_3/main.py
python pytorch_4/VEmotionNet/main.py --config=pytorch_4/VEmotionNet/configs/config_resnet18_noaug.yml --host=server
python pytorch_4/VEmotionNet/main.py --config=pytorch_4/VEmotionNet/configs/config_resnet18_mirror.yml --host=server
python pytorch_5/VEmotionNet/main.py --config=pytorch_5/VEmotionNet/configs/config_exp2_3d_d5_s1.yml --host=server
python pytorch_5/VEmotionNet/main.py --config=pytorch_5/VEmotionNet/configs/config_exp3_3d_d5_s3.yml --host=server
python pytorch/AEmotionNet/main.py --config=pytorch/AEmotionNet/config.yml --host=server
```

Для задания 2 разметка уже включена в my_work/task2/data. Параметр --data-root указывает на каталог с подкаталогами Ryerson и OMGEmotionChallenge. Скрипт split_omg.py создает отдельные списки в OMGEmotionChallenge/task2. Исходные файлы остаются без изменений. Разбиение по клипам сохранено в results/task2_video_features/omg/clips.csv. Результаты на тесте находятся в omg/, на валидации в omg/validation/ и omg/regression/validation/. Для воспроизведения численных результатов задания 2 использованы версии библиотек из video_feature_classification_2/requirements.txt в среде Python 3.10 с PyTorch и OpenCV. Число потоков OpenBLAS, MKL и OpenMP равно четырем. После обучения запустите python report_results.py для обновления таблиц и рисунков.

Для запуска одной классификации добавьте --classification-only. Чтобы выполнить только регрессию заданий 2 и 3, добавьте к соответствующей команде --dataset omg --regression-only. Для проверки дополнительной целевой функции задания 4 запустите следующую команду.

```powershell
python pytorch_4/VEmotionNet/main.py --config=pytorch_4/VEmotionNet/configs/config_resnet18_ccc.yml --host=server --debug
```

Для оценки сохраненных весов заданий 4 и 5 добавьте к нужной команде `--mode test --split validation`. Для этих запусков нужны полные кадры OMG. Отдельная проверка сохранённых результатов не требует кадров и обучения.
