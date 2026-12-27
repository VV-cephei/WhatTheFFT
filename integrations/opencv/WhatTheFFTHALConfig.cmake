# Use from an OpenCV source build with -DOpenCV_HAL=WhatTheFFTHAL.
find_package(whatthefft 0.1 CONFIG REQUIRED)
set(WhatTheFFTHAL_VERSION "${whatthefft_VERSION}")
set(OpenCV_HAL_LIBRARIES whatthefft::whatthefft)
set(OpenCV_HAL_HEADERS "whatthefft/opencv_hal.hpp")
get_target_property(OpenCV_HAL_INCLUDE_DIRS whatthefft::whatthefft INTERFACE_INCLUDE_DIRECTORIES)
