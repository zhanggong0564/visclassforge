'''
@Author       : gongzhang4
@Date         : 2025-11-13 12:00:09
@LastEditors  : zhanggong zhanggong1@sungrowpower.com
@LastEditTime : 2025-11-13 14:33:29
@FilePath     : split_roi.py
@Description  :
'''

import json
import os
import cv2
import numpy as np
import glob


def crop_roi_from_labelme(json_path, image_dir, output_dir=None):
    """
    从labelme生成的json标注文件中裁剪出ROI区域，通过文件名匹配JPG图像

    参数:
        json_path: labelme生成的json文件路径
        image_dir: 图像文件所在目录（你的images文件夹）
        output_dir: 裁剪后的ROI保存目录，默认为与json同目录下的roi_crops文件夹
    """
    # 读取json文件
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 获取json文件名（不含扩展名）用于匹配图像
    json_basename = os.path.splitext(os.path.basename(json_path))[0]
    json_dir = os.path.dirname(os.path.dirname(json_path))

    # 只查找JPG格式的图像（包括.jpg和.jpeg）
    img_path = None
    # 先尝试.jpg扩展名
    possible_path = os.path.join(image_dir, json_basename + '.jpg')
    if os.path.exists(possible_path):
        img_path = possible_path
    # 如果没找到，尝试.jpeg扩展名
    else:
        possible_path = os.path.join(image_dir, json_basename + '.jpeg')
        if os.path.exists(possible_path):
            img_path = possible_path

    # 如果没找到，抛出异常
    if img_path is None or not os.path.exists(img_path):
        raise FileNotFoundError(f"在图像目录 {image_dir} 中未找到与 {json_basename} 匹配的JPG图像文件（.jpg或.jpeg）")

    img_name = os.path.splitext(os.path.basename(img_path))[0]

    # 创建输出目录
    if output_dir is None:
        output_dir = os.path.join(json_dir, 'roi_crops')
    os.makedirs(output_dir, exist_ok=True)

    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图像文件（可能格式不支持或文件损坏）: {img_path}")

    # 处理每个标注区域
    for i, shape in enumerate(data['shapes']):
        # 获取区域类型和坐标
        label = shape['label']
        points = np.array(shape['points'], dtype=np.int32)

        # 对于矩形区域(通常是目标检测的roi)
        if shape['shape_type'] == 'rectangle':
            # 提取矩形坐标
            p1 = points[0]
            p2 = points[2]
            x1, y1 = p1
            x2, y2 = p2
            # 确保坐标顺序正确
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)

            # 裁剪ROI
            roi = img[y_min:y_max, x_min:x_max]

            # 保存裁剪的ROI
            roi_filename = f"{img_name}_roi_{i}_{label}.jpg"
            roi_path = os.path.join(output_dir, roi_filename)
            cv2.imwrite(roi_path, roi)
            print(f"已保存ROI: {roi_path}")

        # 对于多边形区域
        elif shape['shape_type'] == 'polygon':
            # 创建掩码
            mask = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(mask, [points], 255)

            # 应用掩码获取ROI
            roi = cv2.bitwise_and(img, img, mask=mask)

            # 找到边界框以裁剪出最小区域
            x, y, w, h = cv2.boundingRect(points)
            roi_cropped = roi[y : y + h, x : x + w]

            # 保存裁剪的ROI
            roi_filename = f"{img_name}_polygon_{i}_{label}.jpg"
            roi_path = os.path.join(output_dir, roi_filename)
            cv2.imwrite(roi_path, roi_cropped)
            print(f"已保存多边形ROI: {roi_path}")


if __name__ == "__main__":
    # 设置你的文件夹路径
    root = r"/data/zhanggong/workspace/data/mobile_vision/case3/temp4"  # 根目录
    dir_name = os.listdir(root)
    for dir in dir_name:
        root_path = os.path.join(root, dir)
        json_dir = os.path.join(root_path, "jsons")  # 标注文件所在文件夹
        images_dir = os.path.join(root_path, "images")  # 图像所在文件夹

        # 批量处理所有json文件
        for json_file in glob.glob(os.path.join(json_dir, "*.json")):
            print(f"处理文件: {json_file}")
            try:
                crop_roi_from_labelme(json_file, images_dir)
            except Exception as e:
                print(f"处理失败: {str(e)}")
                continue
