import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import time
from scipy import ndimage

def main():
    # 1. Cargar imagen y añadir ruido
    img_clean = cv2.imread('color.jpg', cv2.IMREAD_GRAYSCALE) 
    
    if img_clean is None:
        print("Error: No se pudo cargar la imagen. Asegúrate de que 'color.jpg' está en el directorio.")
        return
    
    # Redimensionar para hacer pruebas más rápidas y evitar problemas de memoria
    img_clean = cv2.resize(img_clean, (256, 256))
    
    # Añadir ruido salt & pepper
    img_noisy = add_salt_pepper_noise(img_clean, prob=0.05)
    
    # 2. Aplicar filtros personalizados
    print("Aplicando filtros personalizados...")
    kernel_size = 3  # Tamaño del kernel reducido para mayor velocidad
    
    # Filtro de media personalizado
    start_time = time.time()
    img_mean_custom = mean_filter(img_noisy, kernel_size)
    custom_mean_time = (time.time() - start_time) * 1000
    
    # Filtro gaussiano personalizado
    start_time = time.time()
    img_gaussian_custom = gaussian_filter(img_noisy, kernel_size, sigma=1)
    custom_gaussian_time = (time.time() - start_time) * 1000
    
    # Filtro de mediana optimizado con SciPy
    start_time = time.time()
    img_median_custom = median_filter(img_noisy, kernel_size)
    custom_median_time = (time.time() - start_time) * 1000
    
    # 3. Aplicar filtros de OpenCV
    print("Aplicando filtros OpenCV...")
    
    # Filtro de media de OpenCV
    start_time = time.time()
    img_mean_opencv = cv2.blur(img_noisy, (kernel_size, kernel_size))
    opencv_mean_time = (time.time() - start_time) * 1000
    
    # Filtro gaussiano de OpenCV
    start_time = time.time()
    img_gaussian_opencv = cv2.GaussianBlur(img_noisy, (kernel_size, kernel_size), 1)
    opencv_gaussian_time = (time.time() - start_time) * 1000
    
    # Filtro de mediana de OpenCV
    start_time = time.time()
    img_median_opencv = cv2.medianBlur(img_noisy, kernel_size)
    opencv_median_time = (time.time() - start_time) * 1000
    
    # 4. Calcular métricas de calidad (PSNR y SSIM)
    print("\nCalculando métricas de calidad...")
    
    metrics = {
        "Original": {"img": img_clean, "time": 0},
        "Ruido": {"img": img_noisy, "time": 0},
        "Media (custom)": {"img": img_mean_custom, "time": custom_mean_time},
        "Media (OpenCV)": {"img": img_mean_opencv, "time": opencv_mean_time},
        "Gauss (custom)": {"img": img_gaussian_custom, "time": custom_gaussian_time},
        "Gauss (OpenCV)": {"img": img_gaussian_opencv, "time": opencv_gaussian_time},
        "Mediana (custom)": {"img": img_median_custom, "time": custom_median_time},
        "Mediana (OpenCV)": {"img": img_median_opencv, "time": opencv_median_time},
    }
    
    for name in metrics:
        if name == "Original":
            metrics[name]["psnr"] = float('inf')
            metrics[name]["ssim"] = 1.0
        else:
            metrics[name]["psnr"] = psnr(img_clean, metrics[name]["img"])
            metrics[name]["ssim"] = ssim(img_clean, metrics[name]["img"])
    
    # 5. Mostrar resultados en consola
    print("\n--- Resultados ---")
    print("{:<20} {:<10} {:<10} {:<15}".format("Filtro", "PSNR (dB)", "SSIM", "Tiempo (ms)"))
    print("-" * 55)
    
    for name, data in metrics.items():
        psnr_val = "∞" if data["psnr"] == float('inf') else f"{data['psnr']:.1f}"
        print("{:<20} {:<10} {:<10.2f} {:<15.1f}".format(
            name, psnr_val, data["ssim"], data["time"]))
    
    # 6. Visualización de resultados
    plt.figure(figsize=(12, 8))
    
    images_to_show = [
        ("Original", img_clean),
        ("Con ruido", img_noisy),
        ("Media (custom)", img_mean_custom),
        ("Gauss (OpenCV)", img_gaussian_opencv),
        ("Mediana (custom)", img_median_custom),
        ("Mediana (OpenCV)", img_median_opencv)
    ]
    
    for i, (title, img) in enumerate(images_to_show):
        plt.subplot(2, 3, i + 1)
        plt.imshow(img, cmap='gray', vmin=0, vmax=255)
        plt.title(title)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('resultados_filtros.png', dpi=300, bbox_inches='tight')
    plt.show()

def add_salt_pepper_noise(image, prob=0.05):
    """Añade ruido salt & pepper a la imagen"""
    output = np.copy(image)
    # Salt (blanco)
    salt = np.random.rand(*image.shape) < prob / 2
    output[salt] = 255
    # Pepper (negro)
    pepper = np.random.rand(*image.shape) < prob / 2
    output[pepper] = 0
    return output

def mean_filter(image, kernel_size=3):
    """Filtro de media personalizado"""
    kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
    return cv2.filter2D(image, -1, kernel)

def gaussian_filter(image, kernel_size=3, sigma=1):
    """Filtro gaussiano personalizado"""
    ax = np.linspace(-(kernel_size - 1) / 2, (kernel_size - 1) / 2, kernel_size)
    x, y = np.meshgrid(ax, ax)
    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    kernel = kernel / np.sum(kernel)
    return cv2.filter2D(image, -1, kernel)

def median_filter(image, kernel_size=3):
    """Filtro de mediana optimizado usando SciPy"""
    return ndimage.median_filter(image, size=kernel_size)

if __name__ == "__main__":
    main()