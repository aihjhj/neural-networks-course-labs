# Нейронные сети · Распознавание эмоций

**[Скачать все шесть работ одним архивом / 下载完整提交包](https://github.com/aihjhj/neural-networks-course-labs/releases/download/v1.0/course-labs.zip)**

[Сводный отчёт (PDF)](labs/reports/LaTeX/main.pdf) · [中文总报告 (PDF)](labs/reports/LaTeX/main-zh.pdf) · [Инструкции по запуску](labs/README.md) · [Результаты](labs/results/)

В архиве `course-labs.zip` находятся все 565 файлов, включая исходный код, данные, веса моделей и отчёты. Для проверки распакуйте архив и выполните `python check_submission.py` в каталоге с этим скриптом. Он проверяет 564 файла по списку SHA-256.

## Отчёты по заданиям

| № | Русский | 中文 |
|---|---|---|
| 1 | [Визуализация многомерных данных](labs/reports/PDF/01_%D0%92%D0%B8%D0%B7%D1%83%D0%B0%D0%BB%D0%B8%D0%B7%D0%B0%D1%86%D0%B8%D1%8F%20%D0%BC%D0%BD%D0%BE%D0%B3%D0%BE%D0%BC%D0%B5%D1%80%D0%BD%D1%8B%D1%85%20%D0%B4%D0%B0%D0%BD%D0%BD%D1%8B%D1%85.pdf) | [多维数据可视化](labs/reports/PDF/%E4%B8%AD%E6%96%87%E8%AF%91%E6%9C%AC/01_%E5%A4%9A%E7%BB%B4%E6%95%B0%E6%8D%AE%E5%8F%AF%E8%A7%86%E5%8C%96.pdf) |
| 2 | [Классификация эмоций по лицу](labs/reports/PDF/02_%D0%9A%D0%BB%D0%B0%D1%81%D1%81%D0%B8%D1%84%D0%B8%D0%BA%D0%B0%D1%86%D0%B8%D1%8F%20%D1%8D%D0%BC%D0%BE%D1%86%D0%B8%D0%B9%20%D0%BF%D0%BE%20%D0%BB%D0%B8%D1%86%D1%83.pdf) | [基于人脸的情绪分类](labs/reports/PDF/%E4%B8%AD%E6%96%87%E8%AF%91%E6%9C%AC/02_%E5%9F%BA%E4%BA%8E%E4%BA%BA%E8%84%B8%E7%9A%84%E6%83%85%E7%BB%AA%E5%88%86%E7%B1%BB.pdf) |
| 3 | [Классификация эмоций по речи](labs/reports/PDF/03_%D0%9A%D0%BB%D0%B0%D1%81%D1%81%D0%B8%D1%84%D0%B8%D0%BA%D0%B0%D1%86%D0%B8%D1%8F%20%D1%8D%D0%BC%D0%BE%D1%86%D0%B8%D0%B9%20%D0%BF%D0%BE%20%D1%80%D0%B5%D1%87%D0%B8.pdf) | [基于语音的情绪分类](labs/reports/PDF/%E4%B8%AD%E6%96%87%E8%AF%91%E6%9C%AC/03_%E5%9F%BA%E4%BA%8E%E8%AF%AD%E9%9F%B3%E7%9A%84%E6%83%85%E7%BB%AA%E5%88%86%E7%B1%BB.pdf) |
| 4 | [Сеть ResNet18 для регрессии эмоций](labs/reports/PDF/04_%D0%A1%D0%B5%D1%82%D1%8C%20ResNet18%20%D0%B4%D0%BB%D1%8F%20%D1%80%D0%B5%D0%B3%D1%80%D0%B5%D1%81%D1%81%D0%B8%D0%B8%20%D1%8D%D0%BC%D0%BE%D1%86%D0%B8%D0%B9.pdf) | [用于情绪回归的ResNet18网络](labs/reports/PDF/%E4%B8%AD%E6%96%87%E8%AF%91%E6%9C%AC/04_%E7%94%A8%E4%BA%8E%E6%83%85%E7%BB%AA%E5%9B%9E%E5%BD%92%E7%9A%84ResNet18%E7%BD%91%E7%BB%9C.pdf) |
| 5 | [Трехмерная свертка для видео](labs/reports/PDF/05_%D0%A2%D1%80%D0%B5%D1%85%D0%BC%D0%B5%D1%80%D0%BD%D0%B0%D1%8F%20%D1%81%D0%B2%D0%B5%D1%80%D1%82%D0%BA%D0%B0%20%D0%B4%D0%BB%D1%8F%20%D0%B2%D0%B8%D0%B4%D0%B5%D0%BE.pdf) | [面向视频的三维卷积](labs/reports/PDF/%E4%B8%AD%E6%96%87%E8%AF%91%E6%9C%AC/05_%E9%9D%A2%E5%90%91%E8%A7%86%E9%A2%91%E7%9A%84%E4%B8%89%E7%BB%B4%E5%8D%B7%E7%A7%AF.pdf) |
| 6 | [Сверточная сеть для спектрограмм](labs/reports/PDF/06_%D0%A1%D0%B2%D0%B5%D1%80%D1%82%D0%BE%D1%87%D0%BD%D0%B0%D1%8F%20%D1%81%D0%B5%D1%82%D1%8C%20%D0%B4%D0%BB%D1%8F%20%D1%81%D0%BF%D0%B5%D0%BA%D1%82%D1%80%D0%BE%D0%B3%D1%80%D0%B0%D0%BC%D0%BC.pdf) | [用于频谱图的卷积神经网络](labs/reports/PDF/%E4%B8%AD%E6%96%87%E8%AF%91%E6%9C%AC/06_%E7%94%A8%E4%BA%8E%E9%A2%91%E8%B0%B1%E5%9B%BE%E7%9A%84%E5%8D%B7%E7%A7%AF%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C.pdf) |

## Файлы для скачивания

Каталог [labs](labs/) предназначен для просмотра на GitHub. Четыре файла больше 100 МиБ доступны только в полном архиве. Для запуска всех заданий скачайте **course-labs.zip** из [Releases](https://github.com/aihjhj/neural-networks-course-labs/releases/tag/v1.0). В автоматически создаваемом архиве **Code → Download ZIP** этих файлов нет.

请点击页面顶部的完整提交包链接下载全部 565 个文件。GitHub 的 **Code → Download ZIP** 缺少以下 4 个大文件。

- `my_work/task2/data/OMGEmotionChallenge/train_data_with_landmarks.txt`
- `my_work/task6/data.npz`
- `results/task4_resnet18/snapshots/Task4_Exp4_ResNet18_Pretrained_cuda0/Task4_Exp4_ResNet18_Pretrained_cuda0_best.model`
- `results/task4_resnet18/snapshots/Task4_ResNet18_NoAug_cuda0/Task4_ResNet18_NoAug_cuda0_best.model`
