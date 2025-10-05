import cv2
import numpy as np
import utlis

########################################################################
# Fotoğraf yolu
pathImage = "1.jpg"
heightImg = 640
widthImg = 480
########################################################################

# Başlangıç
count = 0
img = cv2.imread(pathImage)  # Resmi yükle
img = cv2.resize(img, (widthImg, heightImg))  # RESIZE IMAGE
imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # GRAY SCALE
imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)  # GAUSSIAN BLUR

# Sabit threshold değerleri
threshold1, threshold2 = 100, 200
imgThreshold = cv2.Canny(imgBlur, threshold1, threshold2)  # CANNY EDGE DETECTION
kernel = np.ones((5, 5))
imgDial = cv2.dilate(imgThreshold, kernel, iterations=2)  # DILATION
imgThreshold = cv2.erode(imgDial, kernel, iterations=1)  # EROSION

# CONTOUR'ları bul
contours, hierarchy = cv2.findContours(imgThreshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
biggest, maxArea = utlis.biggestContour(contours)  # EN BÜYÜK CONTOUR'U BUL

if biggest.size != 0:
    biggest = utlis.reorder(biggest)
    pts1 = np.float32(biggest)  # Warp için gerekli noktalar
    pts2 = np.float32([[0, 0], [widthImg, 0], [0, heightImg], [widthImg, heightImg]])
    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    imgWarpColored = cv2.warpPerspective(img, matrix, (widthImg, heightImg))

    # Çerçeve kenarlarını kırp ve yeniden boyutlandır
    imgWarpColored = imgWarpColored[20:imgWarpColored.shape[0] - 20, 20:imgWarpColored.shape[1] - 20]
    imgWarpColored = cv2.resize(imgWarpColored, (widthImg, heightImg))

    # Adaptif Threshold uygulama
    imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
    imgAdaptiveThre = cv2.adaptiveThreshold(imgWarpGray, 255, 1, 1, 7, 2)
    imgAdaptiveThre = cv2.bitwise_not(imgAdaptiveThre)
    imgAdaptiveThre = cv2.medianBlur(imgAdaptiveThre, 3)

    # Son çıktıyı göster
    cv2.imshow("Document Scanner Result", imgAdaptiveThre)

else:
    print("Belirgin bir belge algılanamadı.")
    cv2.imshow("Document Scanner Result", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
