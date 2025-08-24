import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from skimage.transform import radon, downscale_local_mean
from skimage.draw import line
import Vision.VisionTools as vt
import Vision.AdvancedVisionTools as avt
from Vision.DecoratorTools import profile

n_pins = 360
n_update = 50
line_thickness = 1

# Load the image
image_path = r"D:\User\Desktop\string\boat.png"
image = vt.imread(image_path, enforce_grayscale=True)
image = 255 - image

# image = vt.morph('dilate', cv2.Canny(image, 100, 200), (3, 3))

# Cut image to square and remove pixels outside circle
if image.shape[0] > image.shape[1]:
    image = image[image.shape[0]//2 - image.shape[1]//2:image.shape[0]//2 - image.shape[1]//2 + image.shape[1], :]
elif image.shape[1] > image.shape[0]:
    image = image[:, image.shape[1]//2 - image.shape[0]//2:image.shape[1]//2 - image.shape[0]//2 + image.shape[0]]
r = min(image.shape) / 2
r_coor = vt.r_coordinates(image)
r_bad = r_coor > r
image[r_bad] = 0
image_string_all = np.zeros(image.shape, np.uint8)  # Empty string image

# Calculate pin positions
pin_angles = np.linspace(0, 2*np.pi, n_pins)
pins_uv = np.array([r - 0.5 + r * np.sin(pin_angles), r - 0.5 - r * np.cos(pin_angles)]).T
pins_uv = vt.intr(np.fix(pins_uv - r) + r)

# ------------------------------- Radon solve -----------------------------------
def radon_solve():
    # Calculate correction factor for radon pathlength being shorter near side of circle
    correction_curve = np.sqrt(r**2 - r_coor[vt.intr(r), :]**2) + r/4
    correction_curve = correction_curve.max()/correction_curve
    n_sinogram_udpate = n_update

    # Setup graphs
    start_time = time.time()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 9))
    ax1.set_title("Remaining")
    ax2.set_title("Original")
    ax2.imshow(image, cmap='Greys')
    ax3.add_patch(Polygon(pins_uv, False, ec=(1, 0, 0), fill=False, ls="--"))
    fig.tight_layout()
    plt.pause(0.1)

    # Perform Radon transform
    theta = np.arange(0, 180, 1)
    for i in range(10000):
        if i % n_sinogram_udpate == 0:
            pixel_increase = (cv2.add(image_string_all, 60) - image_string_all)
            pixel_increase[r_bad] = 0
            missing_increase = cv2.subtract(image, image_string_all)
            over_increase = cv2.subtract(pixel_increase, missing_increase)
            good_increase = missing_increase - cv2.subtract(missing_increase, pixel_increase)
            improvement = good_increase.astype(float) - over_increase / 4

            sinogram = radon(improvement, theta=theta, preserve_range=True)
            sinogram *= correction_curve[:, None]

        # Find best line
        dist_px, angle_idx = vt.argmax_nd(sinogram)
        sinogram_max = sinogram[dist_px, angle_idx]
        angle = theta[angle_idx]
        sc = np.array([vt.sind(angle), vt.cosd(angle)])
        line_center_uv = np.array([r - (r - dist_px) * sc[1], r + (r - dist_px) * sc[0]])
        line_r = np.sqrt(r**2 - np.linalg.norm(line_center_uv - r)**2)
        line_ends = line_center_uv + [line_r * sc, -line_r * sc]

        # Convert line to corresponding pins
        pin_idx = [np.linalg.norm(le - pins_uv, axis=1).argmin() for le in line_ends]
        if pin_idx[0] == pin_idx[1]:
            break

        # Update string image
        image_string_single = np.zeros(image.shape, np.uint8)
        # avt.draw_line_segment_on_image(image_string_single, pins_uv[pin_idx[0]], pins_uv[pin_idx[1]], (60, 60, 60), 3, inplace=True)
        avt.draw_line_segment_on_image(image_string_single, line_ends[0], line_ends[1], (60, 60, 60), line_thickness, inplace=True)
        cv2.blur(image_string_single, (3, 3), dst=image_string_single)
        cv2.add(image_string_all, image_string_single, dst=image_string_all)

        # Debug plotting
        if i % n_update == 0:
            ax1.clear()
            ax3.clear()
            ax1.imshow(improvement, cmap='Greys_r', vmin=-60, vmax=60)
            ax1.add_patch(Polygon(line_ends, False, ec=(1, 0, 0), fill=False, ls="--"))
            ax3.set_title(f"Output at {i} strings")
            ax3.imshow(image_string_all, cmap='Greys', vmin=0, vmax=255)
            fig.canvas.draw()
            fig.canvas.flush_events()

        # Update input image
        vt.image_crop(sinogram, (dist_px, angle_idx), (sinogram.shape[0] // 10, 18), True, assign=0)
        print(f"{time.time() - start_time:.0f} sec: {i} strings added. Intensity improvement {sinogram_max:.0f}")

        # Calculate stopping criteria
        if sinogram_max <= 0:
            break


# ------------------------------- Greedy approach -------------------------------
# Find starting pin
is0 = image.sum(axis=0)
is1 = image.sum(axis=1)
if is0.max() > is1.max():
    u0 = u1 = is0.argmax()
    v0, v1 = vt.find(~(r_bad[:, u0]))[[0, -1]]
else:
    v0 = v1 = is1.argmax()
    u0, u1 = vt.find(~(r_bad[v0, :]))[[0, -1]]
line_ends = [[u0, v0], [u1, v1]]
pin_idx = [np.linalg.norm(le - pins_uv, axis=1).argmin() for le in line_ends]

start_pin = pin_idx[0]

def greedy_solve():
    pin_list = [start_pin]
    improvement = image.copy()
    image_string_all = np.zeros(image.shape, np.uint8)  # Empty string image

    # Setup graphs
    start_time = time.time()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 9))
    ax2.set_title("Original")
    ax2.imshow(image, cmap='Greys')
    ax3.add_patch(Polygon(pins_uv, False, ec=(1, 0, 0), fill=False, ls="--"))
    fig.tight_layout()
    plt.pause(0.1)

    for i in range(10000):
        pin_score = np.zeros(n_pins)
        pin_last = pin_list[-1]
        pin_last_uv = pins_uv[pin_last]
        for n in range(n_pins):
            if abs(n - pin_last) < 0.1 * n_pins or abs(n - pin_last) > 0.9 * n_pins:
                continue
            rr, cc = line(pin_last_uv[1], pin_last_uv[0], pins_uv[n][1], pins_uv[n][0])
            pin_score[n] = improvement[rr, cc].mean()

        pin_list.append(pin_score.argmax())
        sinogram_max = pin_score.max()

        # Update string image
        image_string_single = np.zeros(image.shape, np.uint8)
        avt.draw_line_segment_on_image(image_string_single, pins_uv[pin_list[-2]], pins_uv[pin_list[-1]], (60, 60, 60), line_thickness, inplace=True)
        cv2.blur(image_string_single, (3, 3), dst=image_string_single)
        cv2.add(image_string_all, image_string_single, dst=image_string_all)

        # Debug plotting
        if i % n_update == 0:
            ax1.clear()
            ax3.clear()
            ax1.imshow(improvement, cmap='Greys_r', vmin=-60, vmax=60)
            ax1.add_patch(Polygon(pins_uv[pin_list[-2:]], False, ec=(1, 0, 0), fill=False, ls="--"))
            ax3.set_title(f"Output at {i} strings")
            ax3.imshow(image_string_all, cmap='Greys', vmin=0, vmax=255)
            fig.canvas.draw()
            fig.canvas.flush_events()

        # Update input image
        pixel_increase = (cv2.add(image_string_all, 60) - image_string_all)
        pixel_increase[r_bad] = 0
        missing_increase = cv2.subtract(image, image_string_all)
        over_increase = cv2.subtract(pixel_increase, missing_increase)
        good_increase = missing_increase #- cv2.subtract(missing_increase, pixel_increase)
        improvement = good_increase.astype(float) - over_increase / 4
        print(f"{time.time() - start_time:.0f} sec: {i} strings added. Intensity improvement {sinogram_max:.0f}")

        # Calculate stopping criteria
        if sinogram_max <= 0:
            break


# ------------------------------- Greedy upsample approach -------------------------------

upscale_factor = 4
string_thickess = 0.2  # mm
real_diameter = 500  # mm
desired_size_diameter = real_diameter/string_thickess
suggested_upscale_factor = desired_size_diameter/image.shape[0]


# @profile
def upscale_solve():
    pin_list = [start_pin]
    image_highres = cv2.resize(image, None, fx=upscale_factor, fy=upscale_factor)
    image_f = image_highres.astype(int)
    ru = min(image_highres.shape) / 2
    pins_uv_highres = np.array([ru - 0.5 + ru * np.sin(pin_angles), ru - 0.5 - ru * np.cos(pin_angles)]).T
    pins_uv_highres = vt.intr(np.fix(pins_uv_highres - ru) + ru)

    improvement = image_highres.copy()
    image_string_highres = np.zeros(image_highres.shape, int)  # Empty string image

    # Setup graphs
    start_time = time.time()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 9))
    ax2.set_title("Original")
    ax2.imshow(image, cmap='Greys')
    ax3.add_patch(Polygon(pins_uv, False, ec=(1, 0, 0), fill=False, ls="--"))
    fig.tight_layout()
    plt.pause(0.1)

    for i in range(10000):
        pin_score = np.zeros(n_pins)
        pin_last = pin_list[-1]
        pin_last_uv = pins_uv_highres[pin_last]
        for n in range(n_pins):
            if abs(n - pin_last) < 0.1 * n_pins or abs(n - pin_last) > 0.9 * n_pins:
                continue
            rr, cc = line(pin_last_uv[1], pin_last_uv[0], pins_uv_highres[n][1], pins_uv_highres[n][0])
            pin_score[n] = improvement[rr, cc].mean()

        pin_list.append(pin_score.argmax())
        sinogram_max = pin_score.max()

        # Update string image
        rr_u, cc_u = line(pins_uv_highres[pin_list[-2]][1], pins_uv_highres[pin_list[-2]][0],
                          pins_uv_highres[pin_list[-1]][1], pins_uv_highres[pin_list[-1]][0])
        image_string_highres[rr_u, cc_u] = 255

        # Debug plotting
        if i % n_update == 0:
            ax1.clear()
            ax3.clear()
            ax1.imshow(improvement, cmap='Greys_r', vmin=-60, vmax=60)
            ax1.add_patch(Polygon(pins_uv_highres[pin_list[-2:]], False, ec=(1, 0, 0), fill=False, ls="--"))
            ax3.set_title(f"Output at {i} strings")
            image_string_all = downscale_local_mean(image_string_highres, (upscale_factor, upscale_factor))
            ax3.imshow(image_string_all, cmap='Greys', vmin=0, vmax=255)
            fig.canvas.draw()
            fig.canvas.flush_events()

        # Update input image
        improvement = image_f - image_string_highres
        # pixel_increase = (cv2.add(image_string_all, 60) - image_string_all)
        # pixel_increase[r_bad] = 0
        # missing_increase = cv2.subtract(image, image_string_all)
        # over_increase = cv2.subtract(pixel_increase, missing_increase)
        # good_increase = missing_increase #- cv2.subtract(missing_increase, pixel_increase)
        # improvement = good_increase.astype(float) - over_increase / 4
        print(f"{time.time() - start_time:.0f} sec: {i} strings added. Intensity improvement {sinogram_max:.0f}")

        # Calculate stopping criteria
        if sinogram_max <= 3:
            break
    _ = 'bp'


n_recalc_score = n_update
save_instructions = True

def potential_solve():
    string_length_used = 0  # measured in image diameters
    pin_list = [start_pin]
    image_highres = cv2.resize(image, None, fx=upscale_factor, fy=upscale_factor)
    image_f = image_highres.astype(int)
    ru = min(image_highres.shape) / 2
    pins_uv_highres = np.array([ru - 0.5 + ru * np.sin(pin_angles), ru - 0.5 - ru * np.cos(pin_angles)]).T
    pins_uv_highres = vt.intr(np.fix(pins_uv_highres - ru) + ru)

    improvement = image_highres.copy()
    image_string_highres = np.zeros(image_highres.shape, int)  # Empty string image

    # Setup graphs
    start_time = time.time()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 9))
    ax2.set_title("Original")
    ax2.imshow(image, cmap='Greys')
    ax3.add_patch(Polygon(pins_uv, closed=False, ec=(1, 0, 0), fill=False, ls="--"))
    fig.tight_layout()
    plt.pause(0.1)

    def calc_pins_score(improvement):
        score = np.zeros((n_pins, n_pins))
        for n in range(n_pins):
            for m in range(n_pins):
                if abs(n - m) < 0.1 * n_pins or abs(n - m) > 0.9 * n_pins or n > m:
                    continue
                rr, cc = line(pins_uv_highres[m][1], pins_uv_highres[m][0], pins_uv_highres[n][1], pins_uv_highres[n][0])
                score[n, m] = score[m, n] = improvement[rr, cc].mean()
        return score

    for i in range(10000):
        if i % n_recalc_score == 0:
            pins_score = calc_pins_score(improvement)

        pin_potential = pins_score.max(axis=0)
        pin_score = pins_score[pin_list[-1], :] + pin_potential * 0.75

        pin_list.append(pin_score.argmax())
        sinogram_max = pin_score.max()
        pins_score[pin_list[-1], pin_list[-2]] = pins_score[pin_list[-2], pin_list[-1]] = 0

        # Update string image
        rr_u, cc_u = line(pins_uv_highres[pin_list[-2]][1], pins_uv_highres[pin_list[-2]][0],
                          pins_uv_highres[pin_list[-1]][1], pins_uv_highres[pin_list[-1]][0])
        image_string_highres[rr_u, cc_u] = 255
        string_length_used += len(rr_u) / image_string_highres.shape[0]

        # Debug plotting
        if i % n_update == 0:
            ax1.clear()
            ax3.clear()
            ax1.imshow(improvement, cmap='Greys_r', vmin=-60, vmax=60)
            ax1.add_patch(Polygon(pins_uv_highres[pin_list[-2:]], closed=False, ec=(1, 0, 0), fill=False, ls="--"))
            ax3.set_title(f"Output at {i} strings")
            image_string_all = downscale_local_mean(image_string_highres, (upscale_factor, upscale_factor))
            ax3.imshow(image_string_all, cmap='Greys', vmin=0, vmax=255)
            fig.canvas.draw()
            fig.canvas.flush_events()
        if save_instructions:
            image_string_all = 255 - downscale_local_mean(image_string_highres, (upscale_factor, upscale_factor)).astype(np.uint8)
            image_instruction = avt.draw_line_segment_on_image(image_string_all, pins_uv[pin_list[-2]], pins_uv[pin_list[-1]])
            # conv = lambda i: f"{i // 60},{(i % 60)//10},{i % 10}"
            # avt.draw_text_on_image(image_instruction, f"{conv(pin_list[-2])}->{conv(pin_list[-1])}", (20, 700), inplace=True)
            avt.draw_text_on_image(image_instruction, f"{pin_list[-2]}->{pin_list[-1]}", (20, 700), inplace=True)
            cv2.imwrite(rf"D:\User\Desktop\string\instructions\line_{i:04}.jpg", image_instruction)


        # Update input image
        improvement = image_f - image_string_highres
        # pixel_increase = (cv2.add(image_string_all, 60) - image_string_all)
        # pixel_increase[r_bad] = 0
        # missing_increase = cv2.subtract(image, image_string_all)
        # over_increase = cv2.subtract(pixel_increase, missing_increase)
        # good_increase = missing_increase #- cv2.subtract(missing_increase, pixel_increase)
        # improvement = good_increase.astype(float) - over_increase / 4
        print(f"{time.time() - start_time:.0f} sec: {i} strings added. Intensity improvement {sinogram_max:.0f}")

        # improvement = improvement.clip(min=0)
        # if i % 200 == 0:
        #     cv2.imwrite(f"string_{i}.png", 255 - image_string_all)

        # Calculate stopping criteria
        if sinogram_max <= 0:
            break
    _ = 'bp'

# radon_solve()
# greedy_solve()
# upscale_solve()
potential_solve()

_ = 'bp'