# Pixal3D напрямую в Windows

Экспериментальный режим Local 3D Studio для **Windows 11 x64** и **GeForce RTX 40**. Один–четыре снимка преобразуются в сетку без текстур. Результат можно скачать в STL с заданной высотой. Установщик использует готовые CUDA-расширения, поэтому подготовка системы начинается с Python и драйвера NVIDIA.

## Подготовка и запуск

1. Обнови драйвер NVIDIA и проверь, что есть **Python 3.12 x64** или установлен **Astral uv**. Уже установленный Python 3.10 для Hunyuan можно использовать параллельно. Если доступен uv, установщик сам подберёт Python 3.12. Оставь около **35 ГБ свободного места** на диске с `%LOCALAPPDATA%`. Из них примерно **19 ГБ** занимают веса. [Драйверы NVIDIA](https://www.nvidia.com/en-us/drivers/) · [Python для Windows](https://www.python.org/downloads/windows/) · [Установка uv](https://docs.astral.sh/uv/getting-started/installation/)
2. Запроси доступ к **DINOv3 ViT-L/16** на Hugging Face и создай токен **Read** после одобрения. Веса энкодера скачиваются отдельно из официального репозитория Meta. [Запросить доступ к DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) · [Токены](https://huggingface.co/settings/tokens)
3. В PowerShell из папки Local 3D Studio запусти команду ниже. Введи токен в скрытый запрос Hugging Face. При повторном запуске можно дважды щёлкнуть `install_pixal3d_windows.bat`. Сначала установщик проверит доступ к DINOv3 и запустит пробную операцию CUDA, затем начнёт загрузку больших весов.

   ```powershell
   .\install_pixal3d_windows.bat --login
   ```

4. Когда появится сообщение **Pixal3D installed**, закрой другие экземпляры Local 3D Studio и запусти `start_pixal3d_windows.bat`. Браузер откроется по адресу **http://127.0.0.1:7860**. Начни с одного фото и **«Быстро · 512»**.

Окружение, веса и кеш Pixal3D хранятся в `%LOCALAPPDATA%\Local3DStudio\Pixal3D`. STL и PLY сохраняются в `outputs` рядом с приложением. [Как фотографировать несколько ракурсов и сравнивать качество](PIXAL3D.md#как-подобрать-качество)

## Совместимость и проверка

Windows-версия использует Python 3.12, PyTorch 2.8.0+cu128 и Triton Windows 3.4. Установщик проверяет SHA-256 готовых сборок перед установкой. Для CuMesh, FlexGEMM и O-Voxel используются CUDA-ядра SM86, которые NVIDIA поддерживает на Ada SM89. Для NATTEN 0.21.0 используется сборка, содержащая ядра SM89. [CuMesh, FlexGEMM и O-Voxel](https://github.com/Quentincls/localmesh-engine/releases/tag/wheels-cp312-cu128) · [Сборка NATTEN для Ada](https://github.com/dreamrec/ComfyUI-Pixal3D/blob/be0ab403558523575c6beadd1f3e62c68f17ca7a/docs/BUILD_NATTEN.md) · [Совместимость NVIDIA Ada](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html)

Готовые сборки проверены по хешам, метаданным и архитектуре встроенных CUDA-ядер. Нативную генерацию Local 3D Studio с реальными весами на RTX 4070 Super ещё предстоит проверить.

- **Ошибка DLL или CUDA.** Установи актуальный драйвер NVIDIA и пакет Visual C++ Redistributable x64, перезагрузи Windows и повтори установку. [Пакет Microsoft](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- **Доступ к DINOv3 отклонён.** Проверь статус запроса и повтори установку с `--login` и токеном того же аккаунта.
- **Нехватка VRAM.** Закрой приложения, использующие GPU, и повтори с одним фото в режиме 512.
