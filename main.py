# main.py
import os

import warnings
# 1. 屏蔽 OpenCV 的底层 C++ 警告和错误日志
os.environ['OPENCV_LOG_LEVEL'] = 'SILENT'
# 2. 屏蔽 YOLO 运行时的多余输出 (你已经有这句了)
os.environ['YOLO_VERBOSE'] = 'False'

# 3. 屏蔽 Python 的 UserWarning 和 FutureWarning (解决 torchvision 和 torch.load 警告)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
import time
import datetime
import queue
from threading import Thread
import torch  

os.environ['YOLO_VERBOSE'] = 'False'
from ultralytics import YOLO

from deep_sort_pytorch.utils.parser import get_config
from deep_sort_pytorch.deep_sort import DeepSort

from PySide6 import QtWidgets, QtCore, QtGui
from ui import Ui_MWindow

palette = (2 ** 11 - 1, 2 ** 15 - 1, 2 ** 20 - 1)

def xyxy_to_xywh(*xyxy):
    bbox_left = min([xyxy[0].item(), xyxy[2].item()])
    bbox_top = min([xyxy[1].item(), xyxy[3].item()])
    bbox_w = abs(xyxy[0].item() - xyxy[2].item())
    bbox_h = abs(xyxy[1].item() - xyxy[3].item())
    x_c = (bbox_left + bbox_w / 2)
    y_c = (bbox_top + bbox_h / 2)
    return x_c, y_c, bbox_w, bbox_h

def compute_color_for_labels(label):
    color = [int((p * (label ** 2 - label + 1)) % 255) for p in palette]
    return tuple(color)

def draw_boxes(img, bbox, identities=None, offset=(0, 0)):
    for i, box in enumerate(bbox):
        x1, y1, x2, y2 = [int(i) for i in box]
        id = int(identities[i]) if identities is not None else 0
        color = compute_color_for_labels(id)
        label = '{}{:d}'.format("ID:", id)
        t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 2, 2)[0]
        # 【修改】DeepSORT 画线也同步加粗到 3
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.rectangle(img, (x1, y1), (x1 + t_size[0] + 3, y1 + t_size[1] + 4), color, -1)
        cv2.putText(img, label, (x1, y1 + t_size[1] + 4), cv2.FONT_HERSHEY_PLAIN, 2, [255, 255, 255], 2)
    return img

class MWindow(QtWidgets.QMainWindow, Ui_MWindow):
    
    signal_update_treated = QtCore.Signal(QtGui.QImage, int, str)
    signal_update_video_file = QtCore.Signal(QtGui.QImage, QtGui.QImage, int, str)
    signal_log_msg = QtCore.Signal(str)
    signal_reset_video_btn = QtCore.Signal()

    def __init__(self):
        super().__init__()

        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.video_dir = os.path.join(self.base_dir, "video")
        self.model_dir = os.path.join(self.base_dir, "models")
        self.log_dir = os.path.join(self.base_dir, "log")
        self.data_dir = os.path.join(self.base_dir, "data")
        self.image_dir = os.path.join(self.base_dir, "image")
        self.inference_dir = os.path.join(self.base_dir, "inference")
        
        for d in [self.video_dir, self.model_dir, self.log_dir, self.data_dir, self.image_dir, self.inference_dir]:
            os.makedirs(d, exist_ok=True)

        self.is_camera_running = False
        self.is_inferencing = False
        self.is_recording = False
        self.is_video_file_processing = False
        
        self.conf_threshold = 0.50 
        self.ds_max_dist = 0.20
        self.ds_max_age = 70
        self.max_y = 5
        
        self.ori_writer = None          
        self.treated_writer = None      
        self.data_file = None 
        
        self.prev_cam_time = 0
        self.prev_infer_time = 0
        
        self.csv_current_sec = ""
        self.csv_sec_counts = []

        self.setupUI()
        self.center()
        
        self.is_deepsort_enabled = self.deepSortCheck.isChecked()
        self.deepSortCheck.toggled.connect(self.on_deepsort_toggled)

        self.camBtn.clicked.connect(self.toggle_camera) 
        self.stopBtn.clicked.connect(self.stop)
        self.inferBtn.clicked.connect(self.toggle_inference)
        self.recordBtn.clicked.connect(self.toggle_record)
        self.inferVideoBtn.clicked.connect(self.toggle_video_inference) 
        
        self.modelCombo.currentTextChanged.connect(self.change_model)
        self.confSlider.valueChanged.connect(self.change_conf) 
        
        self.distSlider.valueChanged.connect(self.change_max_dist)
        self.ageSlider.valueChanged.connect(self.change_max_age)
        self.distSlider.sliderReleased.connect(self.reload_deepsort)
        self.ageSlider.sliderReleased.connect(self.reload_deepsort)
        
        self.signal_update_treated.connect(self.update_treated_label)
        self.signal_update_video_file.connect(self.update_video_file_labels)
        self.signal_log_msg.connect(self.append_log)
        self.signal_reset_video_btn.connect(self.reset_video_btn)
        
        self.refreshCamBtn.clicked.connect(self.scan_cameras)
        self.cameraCombo.currentIndexChanged.connect(self.on_camera_changed)
        
        self.oriShotBtn.clicked.connect(self.take_ori_screenshot)
        self.treatedShotBtn.clicked.connect(self.take_treated_screenshot)

        self.clearLogBtn.clicked.connect(self.textLog.clear)
        self.saveLogBtn.clicked.connect(self.save_log) 

        self.openModelDirBtn.clicked.connect(lambda: os.startfile(self.model_dir))
        self.openLogDirBtn.clicked.connect(lambda: os.startfile(self.log_dir))
        self.openDataDirBtn.clicked.connect(lambda: os.startfile(self.data_dir))
        self.openVideoDirBtn.clicked.connect(lambda: os.startfile(self.video_dir))
        self.openImageDirBtn.clicked.connect(lambda: os.startfile(self.image_dir))
        self.openInferDirBtn.clicked.connect(lambda: os.startfile(self.inference_dir)) 

        self.timer_camera = QtCore.QTimer()
        self.timer_camera.timeout.connect(self.show_camera)

        self.timer_clock = QtCore.QTimer()
        self.timer_clock.timeout.connect(self.update_clock)
        self.timer_clock.start(1000) 

        if torch.cuda.is_available():
            self.append_log(f"成功检测到GPU: {torch.cuda.get_device_name(0)}")
            self.device = 0  
        else:
            self.append_log("未检测到GPU，使用CPU")
            self.device = 'cpu'

        self.init_deepsort()
        self.scan_cameras()
        self.change_model(self.modelCombo.currentText())

        self.frame_queue = queue.Queue(maxsize=2)
        Thread(target=self.frameAnalyzeThreadFunc, daemon=True).start()
        self.update_clock()

    def center(self):
        qr = self.frameGeometry()
        cp = QtGui.QGuiApplication.primaryScreen().availableGeometry().center()
        qr.moveCenter(cp)
        self.move(qr.topLeft())

    def on_deepsort_toggled(self, checked):
        self.is_deepsort_enabled = checked
        if checked:
            self.append_log("DeepSORT 追踪引擎已激活")
        else:
            self.append_log("DeepSORT 追踪引擎已关闭，回退至纯 YOLO 检测")

    def change_max_dist(self, value):
        self.ds_max_dist = value / 100.0
        self.distLabel.setText(f"特征匹配 (MAX_DIST): {self.ds_max_dist:.2f}")

    def change_max_age(self, value):
        self.ds_max_age = value
        self.ageLabel.setText(f"生命周期 (MAX_AGE): {self.ds_max_age}")

    def reload_deepsort(self):
        self.append_log(f"参数已更新，正在重载后台追踪器 (MAX_DIST={self.ds_max_dist:.2f}, MAX_AGE={self.ds_max_age})")
        self.init_deepsort()

    def init_deepsort(self):
        try:
            cfg = get_config()
            cfg_path = os.path.join(self.base_dir, "deep_sort_pytorch", "configs", "deep_sort.yaml")
            if not os.path.exists(cfg_path):
                self.append_log(f"致命错误：找不到配置文件\n路径: {cfg_path}")
                return
                
            import yaml
            with open(cfg_path, 'r', encoding='utf-8') as f:
                cfg_dict = yaml.load(f.read(), Loader=yaml.FullLoader)
            cfg.update(cfg_dict)
            
            ckpt_rel_path = cfg.DEEPSORT.REID_CKPT.replace("/", os.sep)
            ckpt_path = os.path.join(self.base_dir, ckpt_rel_path)
            if not os.path.exists(ckpt_path):
                self.append_log(f"致命错误：找不到 ReID 权重文件\n路径: {ckpt_path}")
                return
            
            self.deepsort = DeepSort(ckpt_path,
                            max_dist=self.ds_max_dist, 
                            min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
                            nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
                            max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                            max_age=self.ds_max_age,   
                            n_init=cfg.DEEPSORT.N_INIT, 
                            nn_budget=cfg.DEEPSORT.NN_BUDGET,
                            use_cuda=True if self.device != 'cpu' else False)
                            
            self.append_log("DeepSORT 追踪器加载成功！")
        except Exception as e:
            self.append_log(f"DeepSORT 加载发生异常: {str(e)}")

    def take_screenshot(self, label, prefix):
        pixmap = label.pixmap()
        if pixmap and not pixmap.isNull():
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{prefix}_{timestamp}.jpg"
            filepath = os.path.join(self.image_dir, filename)
            pixmap.save(filepath, "JPG")
            self.append_log(f"截图已保存至: image/{filename}")
        else:
            self.append_log("当前没有画面可截取！")

    def take_ori_screenshot(self):
        self.take_screenshot(self.label_ori_video, "ori")

    def take_treated_screenshot(self):
        self.take_screenshot(self.label_treated, "treated")

    def scan_cameras(self):
        self.append_log("正在扫描可用摄像头...")
        available_cameras = []
        for i in range(3):  
            # 【修改前】cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) # 【修改后】直接传索引
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available_cameras.append(f"摄像头 {i}")
                cap.release()
                
        self.cameraCombo.blockSignals(True)
        self.cameraCombo.clear()
        
        if not available_cameras:
            available_cameras.append("未检测到摄像头")
            self.append_log("未能扫描到任何视频输入设备")
        else:
            self.append_log(f"扫描完毕，发现 {len(available_cameras)} 个可用设备")
            
        self.cameraCombo.addItems(available_cameras)
        self.cameraCombo.blockSignals(False)

    def on_camera_changed(self):
        cam_text = self.cameraCombo.currentText()
        if cam_text and "未检测" not in cam_text:
            self.append_log(f"视频源已切换至: {cam_text}")

    def append_log(self, text):
        if self.logTimeCheck.isChecked():
            t_str = datetime.datetime.now().strftime("[%H:%M:%S] ")
            self.textLog.append(t_str + text)
        else:
            self.textLog.append(text)

    def save_log(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.log_dir, f"syslog_{timestamp}.txt")
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(self.textLog.toPlainText())
            self.append_log(f"日志已成功保存至: log/syslog_{timestamp}.txt")
        except Exception as e:
            self.append_log(f"保存日志失败: {str(e)}")

    def update_clock(self):
        now = datetime.datetime.now()
        weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        weekday_str = weekdays[now.weekday()]
        date_str = f"{now.year}年{now.month:02d}月{now.day:02d}日"
        time_part = now.strftime("%H:%M:%S")
        self.clockLabel.setText(f"{date_str} {weekday_str}   {time_part}")

    # 【修改】加入英文标识
    def change_conf(self, value):
        self.conf_threshold = value / 100.0
        self.confLabel.setText(f"置信度 (Conf): {self.conf_threshold:.2f}")

    def change_model(self, model_name):
        self.append_log(f"正在加载模型: {model_name}...")
        self.current_model_name = model_name
        model_path = os.path.join(self.model_dir, model_name)
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.append_log(f"模型 {model_name} 加载完毕")

    def toggle_video_inference(self):
        if self.is_video_file_processing:
            self.is_video_file_processing = False
            self.reset_video_btn()
            self.append_log("视频推理已被手动中止")
        else:
            if self.is_camera_running:
                self.append_log("摄像头正在运行！请先点击[彻底停止]关闭摄像头。")
                return
                
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择要推理的视频", "", "Video Files (*.mp4 *.avi *.mkv)")
            if file_path:
                self.is_video_file_processing = True
                self.append_log(f"开始离线推理视频: {os.path.basename(file_path)}")
                
                self.inferVideoBtn.setText('停止视频推理')
                self.camBtn.setEnabled(False)
                self.inferBtn.setEnabled(False)
                
                Thread(target=self.video_file_thread_func, args=(file_path,), daemon=True).start()

    def reset_video_btn(self):
        self.inferVideoBtn.setText('视频文件离线推理')
        self.camBtn.setEnabled(True)
        self.inferBtn.setEnabled(True)

    def video_file_thread_func(self, file_path):
        cap = cv2.VideoCapture(file_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0: fps = 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.init_deepsort()

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"infer_{timestamp}.mp4"
        out_path = os.path.join(self.inference_dir, out_name)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

        while cap.isOpened() and self.is_video_file_processing:
            t1 = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            ori_ui_frame = cv2.resize(frame, (640, 360))
            img_bgr, p_count, t_info = self.run_yolo_deepsort(frame)
            writer.write(img_bgr)
            
            t2 = time.time()
            process_time = t2 - t1
            current_fps = int(1 / process_time) if process_time > 0 else int(fps)
            
            cv2.putText(ori_ui_frame, f"Read FPS: {current_fps}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            treated_ui_frame = cv2.resize(img_bgr, (640, 360))
            cv2.putText(treated_ui_frame, f"Infer FPS: {current_fps}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            q_ori = self.cv2_to_qimage(ori_ui_frame)
            q_treated = self.cv2_to_qimage(treated_ui_frame)

            self.signal_update_video_file.emit(q_ori, q_treated, p_count, t_info)
            
            actual_process_time = time.time() - t1
            if actual_process_time < 0.030:
                time.sleep(0.030 - actual_process_time)

        cap.release()
        writer.release()
        self.is_video_file_processing = False
        self.signal_log_msg.emit(f"视频推理完成！文件已存入: inference/{out_name}")
        self.signal_reset_video_btn.emit()

    def update_video_file_labels(self, q_ori, q_treated, person_count, track_info_str):
        self.label_ori_video.setPixmap(QtGui.QPixmap.fromImage(q_ori))
        self.update_treated_label(q_treated, person_count, track_info_str)

    def cv2_to_qimage(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, c = img_rgb.shape
        return QtGui.QImage(img_rgb.data, w, h, w * c, QtGui.QImage.Format_RGB888).copy()

    def toggle_inference(self):
        if self.is_video_file_processing:
            self.append_log("离线视频推理中，无法操作实时推理！")
            return
            
        self.is_inferencing = not self.is_inferencing
        if self.is_inferencing:
            self.inferBtn.setText('暂停推理')
            self.append_log(f"推理模块已激活 (模型: {self.current_model_name})")
        else:
            self.inferBtn.setText('开启推理')
            self.append_log("推理模块已暂停")

    def toggle_record(self):
        if not self.is_camera_running:
            self.append_log("请先打开摄像头才能录像！")
            return

        self.is_recording = not self.is_recording
        if self.is_recording:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            ori_path = os.path.join(self.video_dir, f'ori_video_{timestamp}.mp4')
            treated_path = os.path.join(self.video_dir, f'treated_video_{timestamp}.mp4')
            self.ori_writer = cv2.VideoWriter(ori_path, fourcc, 30.0, (1280, 720))
            self.treated_writer = cv2.VideoWriter(treated_path, fourcc, 30.0, (1280, 720))
            self.recordBtn.setText('结束录像')
            self.append_log("开始录像") 
        else:
            if self.ori_writer: self.ori_writer.release()
            if self.treated_writer: self.treated_writer.release()
            self.recordBtn.setText('开始录像')
            self.append_log(f"结束录像，已保存至 video 文件夹")

    def toggle_camera(self):
        if self.is_video_file_processing:
            self.append_log("请先停止离线视频推理，再打开摄像头！")
            return
            
        if not self.is_camera_running:
            cam_text = self.cameraCombo.currentText()
            if "未检测" in cam_text:
                self.append_log("无可用摄像头，无法打开！")
                return
                
            cam_idx = int(cam_text.replace("摄像头 ", ""))
            
            # 【修改前】self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            self.cap = cv2.VideoCapture(cam_idx) # 【修改后】去掉 DSHOW
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            if not self.cap.isOpened(): 
                self.append_log(f"摄像头 {cam_idx} 打开失败")
                return
            
            self.is_camera_running = True
            self.series.clear()
            self.csv_current_sec = ""
            self.csv_sec_counts = []
            
            self.camBtn.setText('关闭摄像头')
            
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            data_filename = os.path.join(self.data_dir, f"chart_data_{timestamp}.csv")
            try:
                self.data_file = open(data_filename, 'w', encoding='utf-8')
                self.data_file.write("Time(HH:MM:SS),AvgPersonCount\n") 
                self.append_log(f"开始按秒记录检测均值至: data 文件夹")
            except Exception as e:
                self.append_log(f"数据记录创建失败: {str(e)}")

            if not self.timer_camera.isActive():
                self.timer_camera.start(33) 
                self.append_log(f"摄像头 {cam_idx} 已启动")
        else:
            self.close_camera_resources()
            self.append_log("摄像头已关闭")

    def close_camera_resources(self):
        self.is_camera_running = False 
        self.timer_camera.stop() 
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release() 
            
        if self.is_recording:
            self.toggle_record()

        if self.data_file is not None and not self.data_file.closed:
            if self.csv_current_sec != "" and len(self.csv_sec_counts) > 0:
                avg_count = sum(self.csv_sec_counts) / len(self.csv_sec_counts)
                self.data_file.write(f"{self.csv_current_sec},{avg_count:.1f}\n")
            self.data_file.close()
            self.data_file = None
            self.append_log("CSV数据记录已自动保存")

        self.camBtn.setText('打开摄像头')
        
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
                
        self.label_ori_video.clear() 
        self.label_treated.clear()
        self.trackInfoBox.clear()

    def show_camera(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        if self.is_recording and self.ori_writer:
            self.ori_writer.write(frame)

        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_cam_time) if self.prev_cam_time else 0
        self.prev_cam_time = curr_time
        
        ui_frame = cv2.resize(frame, (640, 360))
        cv2.putText(ui_frame, f"Read FPS: {int(fps)}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        qImage = self.cv2_to_qimage(ui_frame)
        self.label_ori_video.setPixmap(QtGui.QPixmap.fromImage(qImage)) 

        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
        
        try:
            self.frame_queue.put_nowait(frame.copy())
        except queue.Full:
            pass

    def frameAnalyzeThreadFunc(self):
        while True:
            if not self.is_camera_running:
                time.sleep(0.01)
                continue

            try:
                frame = self.frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            
            if self.is_inferencing:
                img_bgr, person_count, track_info_str = self.run_yolo_deepsort(frame)
            else:
                img_bgr = frame.copy()
                person_count = 0
                track_info_str = "推理未开启"

            if self.is_recording and self.treated_writer:
                self.treated_writer.write(img_bgr)

            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_infer_time) if self.prev_infer_time else 0
            self.prev_infer_time = curr_time
            
            ui_frame = cv2.resize(img_bgr, (640, 360))
            if self.is_inferencing:
                cv2.putText(ui_frame, f"Infer FPS: {int(fps)}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            qImage = self.cv2_to_qimage(ui_frame)
        
            if self.is_camera_running:
                self.signal_update_treated.emit(qImage, person_count, track_info_str)

    def run_yolo_deepsort(self, frame):
        img_bgr = frame.copy()
        person_count = 0
        track_info_str = "画面中未检测到目标"
        
        results = self.model.predict(frame, device=self.device, classes=[0], conf=self.conf_threshold, verbose=False)[0]
        det = results.boxes.data.cpu().numpy() 
        
        if self.is_deepsort_enabled and hasattr(self, 'deepsort'):
            # 【修改】若 DeepSORT 开启，先让 YOLO 把加粗的姿态骨架画上去 (boxes=False 防止原画框与追踪框重叠)
            # 这样可以在画面上同时看到加粗的 Pose 骨架 + DeepSORT 追踪框！
            img_bgr = results.plot(boxes=False, line_width=4)

            xywh_bboxs = []
            confs = []

            if len(det) > 0:
                for *xyxy, conf, cls in det:
                    x_c, y_c, bbox_w, bbox_h = xyxy_to_xywh(*xyxy)
                    xywh_bboxs.append([x_c, y_c, bbox_w, bbox_h])
                    confs.append([conf.item()])

                xywhs = torch.Tensor(xywh_bboxs)
                confss = torch.Tensor(confs)

                outputs = self.deepsort.update(xywhs, confss, frame)

                if len(outputs) > 0:
                    bbox_xyxy = outputs[:, :4]
                    identities = outputs[:, -1]
                    img_bgr = draw_boxes(img_bgr, bbox_xyxy, identities)
                    person_count = len(identities)
                    
                    info_lines = []
                    for i, box in enumerate(bbox_xyxy):
                        x1, y1, x2, y2 = box
                        cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                        info_lines.append(f"{int(identities[i]):03d} ({cx}, {cy})")
                    track_info_str = "    |    ".join(info_lines)
            else:
                self.deepsort.increment_ages()
        else:
            if len(det) > 0:
                # 【修改】如果 DeepSORT 未开启，直接让 YOLO 把框和骨架加粗画出来
                img_bgr = results.plot(line_width=4)
                person_count = len(det)
                track_info_str = "DeepSORT 追踪未开启，当前仅显示 YOLO 检测结果"
                
        return img_bgr, person_count, track_info_str

    def update_treated_label(self, qImage, person_count, track_info_str):
        self.label_treated.setPixmap(QtGui.QPixmap.fromImage(qImage))
        self.chartTitleLabel.setText(f"实时画面检测人数: {person_count} 人")
        
        if track_info_str:
            self.trackInfoBox.setText(track_info_str)
        else:
            self.trackInfoBox.clear()
        
        current_time_ms = QtCore.QDateTime.currentMSecsSinceEpoch()
        self.series.append(current_time_ms, person_count)
        
        if self.series.count() > 300:
            self.series.removePoints(0, self.series.count() - 300)
            
        if self.data_file is not None and not self.data_file.closed:
            current_time_str = datetime.datetime.now().strftime("%H:%M:%S")
            
            if current_time_str == self.csv_current_sec:
                self.csv_sec_counts.append(person_count)
            else:
                if self.csv_current_sec != "" and len(self.csv_sec_counts) > 0:
                    avg_count = sum(self.csv_sec_counts) / len(self.csv_sec_counts)
                    self.data_file.write(f"{self.csv_current_sec},{avg_count:.1f}\n")
                    self.data_file.flush() 
                    
                self.csv_current_sec = current_time_str
                self.csv_sec_counts = [person_count]
        
        if person_count > self.max_y:
            self.max_y = person_count + 1
            self.axisY.setRange(0, self.max_y)
            self.axisY.setTickCount(self.max_y + 1)
            
        window_size_ms = 10000 
        self.axisX.setRange(
            QtCore.QDateTime.fromMSecsSinceEpoch(current_time_ms - window_size_ms),
            QtCore.QDateTime.fromMSecsSinceEpoch(current_time_ms)
        )

    def stop(self):
        self.close_camera_resources()
        
        if self.is_video_file_processing:
            self.is_video_file_processing = False
            self.reset_video_btn()
        
        if self.is_inferencing:
            self.is_inferencing = False
            self.inferBtn.setText('开启推理')
            
        self.append_log("彻底停止所有进程")
        self.chartTitleLabel.setText("实时画面检测人数: 0 人")
        self.series.clear()

if __name__ == '__main__':
    app = QtWidgets.QApplication()
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    qss_path = os.path.join(current_dir, "ui.qss")
    if os.path.exists(qss_path):
        with open(qss_path, "r", encoding="utf-8") as f:
            app.setStyleSheet(f.read())
            
    window = MWindow()
    window.show()
    app.exec()