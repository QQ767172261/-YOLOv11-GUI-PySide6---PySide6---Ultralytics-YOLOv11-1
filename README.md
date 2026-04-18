**智慧检测-基于YOLOv11的目标检测系统，gui界面使用的是PySide6，**
该项目可以更换YOLO系列模型，可代做其他目标识别![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3bb4ac0aa3014a379333c72c824f1a5b.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ad4d8a684146461fbebb4b1be82e514b.png)
这是一个基于 **PySide6** 和 **Ultralytics YOLOv11** 的完整目标检测系统代码。

这个系统复刻了你图片中的功能：
1.  **界面风格**：使用了类似的绿色清新风格（通过 QSS 样式表实现）。
2.  **核心功能**：支持图片、视频、摄像头检测。
3.  **模型切换**：支持加载不同的 YOLO 模型（v8/v11/n/s/m 等）。
4.  **数据展示**：左侧显示检测画面，下方表格显示详细信息（类别、置信度、坐标），右侧显示统计信息（耗时、目标数）。

### 项目结构

建议的文件结构如下：

```text
yolo_system/
│
├── main.py              # 主程序代码 (见下文)
├── weights/             # 存放模型权重的文件夹
│   └── yolov11n.pt      # 下载好的 YOLOv11 模型
├── test/                # 测试素材
│   ├── images/          # 图片
│   └── video/           # 视频
└── resources.py         # (可选) 如果有图标资源
```

### 完整代码 (`main.py`)

```python
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QRect
from PySide6.QtGui import QPixmap, QImage, QIcon, QFont
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem,
                               QFileDialog, QMessageBox, QHeaderView, QGroupBox, QFormLayout)

# 导入 Ultralytics YOLO
from ultralytics import YOLO


# ------------------- 1. 工作线程 (防止界面卡顿) -------------------
class DetectionThread(QThread):
    # 定义信号
    change_pixmap_signal = Signal(np.ndarray)  # 发送处理后的图像
    update_table_signal = Signal(pd.DataFrame)  # 发送表格数据
    update_stats_signal = Signal(dict)  # 发送统计信息

    def __init__(self):
        super().__init__()
        self.model = None
        self.source = None
        self.confidence_threshold = 0.25
        self.iou_threshold = 0.45
        self.running = False
        self.is_camera = False

    def load_model(self, model_path):
        self.model = YOLO(model_path)

    def run(self):
        self.running = True
        cap = None

        # 判断输入源类型
        if self.is_camera:
            cap = cv2.VideoCapture(0)
        elif self.source and Path(self.source).suffix in ['.mp4', '.avi', '.mov']:
            cap = cv2.VideoCapture(self.source)

        while self.running:
            start_time = time.time()
            frame = None

            if self.source and Path(self.source).suffix in ['.jpg', '.png', '.jpeg']:
                # 图片模式
                frame = cv2.imread(str(self.source))
                if frame is not None:
                    results, annotated_frame, df = self.process_frame(frame)
                    self.emit_signals(results, annotated_frame, df, start_time)
                self.running = False  # 图片处理完即停止

            elif cap is not None:
                # 视频或摄像头模式
                ret, frame = cap.read()
                if ret:
                    results, annotated_frame, df = self.process_frame(frame)
                    self.emit_signals(results, annotated_frame, df, start_time)
                else:
                    self.running = False
                    if cap:
                        cap.release()

            # 简单的延时控制，防止CPU占用过高
            self.msleep(10)

    def process_frame(self, frame):
        if self.model is None:
            return None, frame, pd.DataFrame()

        # 使用 YOLO 进行推理
        results = self.model(frame, conf=self.confidence_threshold, iou=self.iou_threshold)

        # 解析结果
        result = results[0]
        names = result.names
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)

        # 绘制边界框 (手动绘制以完全控制样式，或者使用 result.plot())
        annotated_frame = result.plot(line_width=2, font_size=12)

        # 准备表格数据
        data = []
        for box, conf, cls in zip(boxes, confs, classes):
            data.append({
                "类别": names[cls],
                "置信度": f"{conf:.2f}",
                "坐标": f"({box[0]}, {box[1]}, {box[2]}, {box[3]})"
            })
        df = pd.DataFrame(data)

        return results, annotated_frame, df

    def emit_signals(self, results, annotated_frame, df, start_time):
        # 计算耗时
        inference_time = (time.time() - start_time) * 1000

        # 统计信息
        stats = {
            "time": f"{inference_time:.2f} ms",
            "count": len(df),
            "max_conf": f"{df['置信度'].max() if not df.empty else 0}"
        }

        # 发送信号
        self.change_pixmap_signal.emit(annotated_frame)
        self.update_table_signal.emit(df)
        self.update_stats_signal.emit(stats)

    def stop(self):
        self.running = False
        self.wait()


# ------------------- 2. 主窗口界面 -------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的目标检测系统")
        self.setGeometry(100, 100, 1200, 800)
        self.setWindowIcon(QIcon())  # 可设置图标

        # 全局变量
        self.current_source = None
        self.thread = DetectionThread()

        # 初始化UI
        self.init_ui()
        self.apply_styles()

    def init_ui(self):
        # 主布局
        main_widget = QWidget()
        main_layout = QHBoxLayout(main_widget)
        self.setCentralWidget(main_widget)

        # --- 左侧：图像显示区域 ---
        self.image_label = QLabel("检测画面")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(800, 600)
        self.image_label.setStyleSheet("background-color: #222; color: #fff; border: 1px solid #555;")

        # --- 右侧：控制面板 ---
        right_panel = QVBoxLayout()
        right_panel.setAlignment(Qt.AlignTop)

        # 1. 文件导入组
        input_group = QGroupBox("文件导入")
        input_layout = QFormLayout()
        self.btn_select_img = QPushButton("请选择图片文件")
        self.btn_select_video = QPushButton("请选择视频文件")
        self.btn_camera = QPushButton("开启摄像头")
        input_layout.addRow(self.btn_select_img)
        input_layout.addRow(self.btn_select_video)
        input_layout.addRow(self.btn_camera)
        input_group.setLayout(input_layout)

        # 2. 检测结果组
        result_group = QGroupBox("检测结果")
        result_layout = QFormLayout()
        self.lbl_time = QLabel("0 ms")
        self.lbl_count = QLabel("0")
        self.lbl_conf = QLabel("0.00")
        result_layout.addRow("用时:", self.lbl_time)
        result_layout.addRow("目标数目:", self.lbl_count)
        result_layout.addRow("最高置信度:", self.lbl_conf)
        result_group.setLayout(result_layout)

        # 3. 表格区域 (放在右侧下方或单独区域，这里放在主布局下方更合适)
        # 为了复刻图片布局，表格放在左图下方，这里我们先构建右侧控制栏
        # 实际上图片布局是：左图(上) + 表格(下) | 右侧控制栏

        # 重新调整主布局结构
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.image_label)

        self.table_widget = QTableWidget()
        self.table_widget.setColumnCount(4)
        self.table_widget.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度", "坐标位置"])
        self.table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        left_layout.addWidget(self.table_widget)

        # 添加到主布局
        main_layout.addLayout(left_layout, 7)
        main_layout.addLayout(right_panel, 3)

        right_panel.addWidget(input_group)
        right_panel.addWidget(result_group)

        # 4. 操作按钮
        self.btn_save = QPushButton("保存结果")
        self.btn_stop = QPushButton("停止检测")
        self.btn_stop.setStyleSheet("background-color: #ff4d4d; color: white;")

        right_panel.addWidget(self.btn_save)
        right_panel.addWidget(self.btn_stop)

        # --- 信号槽连接 ---
        self.btn_select_img.clicked.connect(self.select_image)
        self.btn_select_video.clicked.connect(self.select_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_save.clicked.connect(self.save_result)

        # 线程信号连接
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.update_table_signal.connect(self.update_table)
        self.thread.update_stats_signal.connect(self.update_stats)

    def apply_styles(self):
        # 模仿图片中的绿色清新风格
        style = """
        QMainWindow {
            background-color: #e0f7e0;
        }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #8bc34a;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 15px;
            background-color: #f1f8e9;
        }
        QPushButton {
            background-color: #4caf50;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            font-size: 14px;
        }
        QPushButton:hover {
            background-color: #45a049;
        }
        QLabel {
            font-size: 14px;
            color: #333;
        }
        QTableWidget {
            background-color: white;
            gridline-color: #ccc;
        }
        """
        self.setStyleSheet(style)

    # --- 功能逻辑 ---
    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.bmp)")
        if file_path:
            self.current_source = file_path
            self.run_detection(is_camera=False)

    def select_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_path:
            self.current_source = file_path
            self.run_detection(is_camera=False)

    def open_camera(self):
        self.current_source = "0"
        self.run_detection(is_camera=True)

    def run_detection(self, is_camera=False):
        if not Path("weights/yolov11n.pt").exists():
            QMessageBox.warning(self, "错误", "未找到模型权重文件 weights/yolov11n.pt")
            return

        self.thread.stop()  # 停止旧线程
        self.thread = DetectionThread()
        self.thread.load_model("weights/yolov11n.pt")
        self.thread.source = self.current_source
        self.thread.is_camera = is_camera
        self.thread.start()

    def stop_detection(self):
        self.thread.stop()
        self.image_label.setText("检测已停止")

    def update_image(self, cv_img):
        # OpenCV BGR 转 Qt RGB
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(p))

    def update_table(self, df):
        self.table_widget.setRowCount(0)
        for i in range(len(df)):
            self.table_widget.insertRow(i)
            self.table_widget.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.table_widget.setItem(i, 1, QTableWidgetItem(str(self.current_source)[-15:] + "..."))
            self.table_widget.setItem(i, 2, QTableWidgetItem(df.iloc[i]["类别"]))
            self.table_widget.setItem(i, 3, QTableWidgetItem(df.iloc[i]["置信度"]))
            self.table_widget.setItem(i, 4, QTableWidgetItem(df.iloc[i]["坐标"]))

    def update_stats(self, stats):
        self.lbl_time.setText(stats['time'])
        self.lbl_count.setText(str(stats['count']))
        self.lbl_conf.setText(stats['max_conf'])

    def save_result(self):
        # 简单实现：保存当前表格内容
        if self.table_widget.rowCount() == 0:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "保存结果", "", "CSV Files (*.csv)")
        if file_path:
            df = pd.DataFrame()
            for row in range(self.table_widget.rowCount()):
                row_data = []
                for col in range(self.table_widget.columnCount()):
                    item = self.table_widget.item(row, col)
                    row_data.append(item.text() if item is not None else "")
                df = pd.concat([df, pd.DataFrame([row_data])], ignore_index=True)
            df.to_csv(file_path, index=False)
            QMessageBox.information(self, "成功", "结果已保存")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
```

### 代码核心解析

1.  **DetectionThread (多线程)**：
    -   **为什么要用线程？** OpenCV 读取视频或摄像头是一个阻塞操作（`cap.read()`），如果直接在主界面运行，界面会“假死”无法点击。
    -   **信号机制**：线程处理完一帧图像后，通过 `Signal` 将 `numpy` 数组发送给主线程更新界面，保证了线程安全。

2.  **YOLOv11 集成**：
    -   `self.model = YOLO(model_path)`：加载模型。
    -   `results = self.model(frame, ...)`：进行推理。
    -   `result.plot()`：这是 Ultralytics 内置的非常方便的函数，直接在图像上画出框和标签，省去了手动绘制的繁琐代码。

3.  **界面美化 (QSS)**：
    -   使用了类似于 CSS 的 QSS 语法。
    -   `background-color: #e0f7e0;` 设置了整体的浅绿背景，模仿截图中的风格。
    -   按钮和 GroupBox 都进行了圆角和边框处理。

4.  **模型更换**：
    -   只需将不同的 `.pt` 文件（如 `yolov8s.pt`, `yolov11m.pt`）放入 `weights` 文件夹。
    -   在代码 `self.thread.load_model("...")` 处修改路径即可，或者可以扩展 UI 增加一个下拉框来选择模型。

### 如何运行

1.  将上述代码保存为 `main.py`。
2.  下载 `yolov11n.pt` 权重文件放入 `weights` 文件夹（如果没有该文件夹请新建）。
3.  在终端运行：`python main.py`。

这套代码提供了一个坚实的基础，你可以在此基础上增加“置信度滑动条”、“IOU 设置”等更多高级功能。
