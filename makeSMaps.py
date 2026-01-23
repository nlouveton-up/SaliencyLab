
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pySaliencyMap import pySaliencyMap, pySaliencyMapDefs


def get_smaps(image_path):
    img = cv2.imread(image_path)
    # initialize
    imgsize = img.shape
    img_width  = imgsize[1]
    img_height = imgsize[0]
    sm = pySaliencyMap.pySaliencyMap(img_width, img_height)
    # computation
    saliency_map = sm.SMGetSM(img)
    binarized_map = sm.SMGetBinarizedSM(img)
    salient_region = sm.SMGetSalientRegion(img)

    return img, saliency_map, binarized_map, salient_region


def save_smaps(saliency_map, binarized_map, salient_region):
    # sauvegarder
    cv2.imwrite("./data/im_saliency_map.png", np.array(saliency_map * 255))
    cv2.imwrite('./data/im_saliency_bin_map.png', binarized_map)
    cv2.imwrite('./data/im_salient_region.png', salient_region)
    cv2.destroyAllWindows()



def viz_smaps(img, saliency_map, binarized_map, salient_region):
    # visualize
    plt.subplot(2,2,1), plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Input image')
    plt.subplot(2,2,2), plt.imshow(saliency_map, 'gray')
    plt.title('Saliency map')

    plt.subplot(2,2,3), plt.imshow(binarized_map)
    plt.title('Binarilized saliency map')

    plt.subplot(2,2,4), plt.imshow(cv2.cvtColor(salient_region, cv2.COLOR_BGR2RGB))
    plt.title('Salient region')

    plt.show()


# demo
if __name__ == '__main__':

    img, saliency_map, binarized_map, salient_region = get_smaps('./data/Tour_Eiffel_Wikimedia_Commons.jpg')
    save_smaps(saliency_map, binarized_map, salient_region)
    viz_smaps(img, saliency_map, binarized_map, salient_region)
