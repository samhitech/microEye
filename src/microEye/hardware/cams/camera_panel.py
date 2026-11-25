import logging
import os
import re
import threading
import traceback
from queue import Queue
from typing import Optional, Union

import numpy as np
from pyqtgraph.parametertree import Parameter

from microEye.analysis.tools.roi_selectors import (
    MultiRectangularROISelector,
    convert_pos_size_to_rois,
    convert_rois_to_pos_size,
)
from microEye.hardware.cams import naming
from microEye.hardware.cams.camera_options import CameraOptions, CamParams
from microEye.hardware.cams.jobs import AcquisitionJob
from microEye.hardware.cams.line_profiler import LineProfiler
from microEye.hardware.cams.micam import miCamera
from microEye.hardware.cams.shortcuts import (
    CameraShortcutsWidget,
)
from microEye.images.uImage import uImage
from microEye.qt import QDateTime, Qt, QtCore, QtWidgets, Signal, Slot
from microEye.utils.display import DisplayManager, fast_autolevels_opencv
from microEye.utils.gui_helper import get_scaling_factor
from microEye.utils.metadata_tree import MetadataEditorTree, MetaParams
from microEye.utils.thread_worker import QThreadWorker

logger = logging.getLogger(__name__)

class Camera_Panel(QtWidgets.QGroupBox):
    '''
    A Qt Widget base class for controlling a camera | Inherits QGroupBox
    '''

    exposureChanged = Signal()
    asyncFreerun = Signal(str, threading.Event)
    updateStatsSignal = Signal(tuple)
    updateRangeSignal = Signal(int, int)

    FACTOR = 1.0  # exposure time factor to convert to ms

    def __init__(self, cam: miCamera, mini=False, *args, **kwargs):
        '''
        Initializes a new Camera_Panel Qt widget.

        Inherits QGroupBox.

        Parameters
        ----------
        cam : miCamera
            Camera python adapter.

        mini : bool, optional
            Flag indicating if this is a mini camera panel, by default False.

        Other Parameters
        ---------------
        *args
            Arguments to pass to the QGroupBox constructor.

        **kwargs
            Keyword arguments to pass to the QGroupBox constructor.
        '''
        super().__init__(*args, **kwargs)

        DisplayManager.instance()

        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowCloseButtonHint)

        self._cam = cam  # miCamera
        # flag true if master (always the first added camera is master)
        self.master = False

        self.c_worker = None  # worker for capturing
        self.d_worker = None  # worker for display
        self.s_worker = None  # worker for saving

        self.asyncFreerun.connect(
            lambda prefix, event: self.start_free_run(Prefix=prefix, Event=event)
        )

        self._threadpool = (
            QtCore.QThreadPool.globalInstance()
        )  # the threadpool for workers

        # flag true to close camera adapter and dispose it
        self._dispose_cam = False
        # set while settings read from the camera are shown, so they are not
        # sent back to it
        self._showing_readback = False
        self._buffer = Queue()  # data memory stack
        self._temps = Queue()  # camera sensor temperature stack
        # stack of (frame, temperature) tuples (for saving)
        self.frame = None
        self._frames = Queue()
        # reserved for saving
        home = os.path.expanduser('~')

        self._directory = os.path.join(home, 'Desktop')  # save directory
        self._save_path = ''  # save path
        self._save_prefix = ''

        # acquisition job info class
        self.acq_job = None

        self.mini = mini

        # Line Profiler
        self.lineProfiler = LineProfiler()

        # Initialize the layout and widgets
        self._init_layout()
        # Initialize tabs
        self._init_tabs()
        # Initialize camera options
        self._init_camera_options()

        CameraOptions.combine_params(self.PARAMS)

        # Initialize camera metadata
        self._init_camera_metadata()
        # Initialize camera specific settings
        self._init_camera_specific()

        # Initialize shortcuts
        self._init_shortcuts()
        # Initialize context menu
        self._init_context_menu()

    def _init_layout(self):
        # main layout
        self.main_layout = QtWidgets.QVBoxLayout()

        # set main layout
        self.setLayout(self.main_layout)

    def _init_tabs(self):
        # the main tab widget
        self.main_tab_view = QtWidgets.QTabWidget()
        self.main_layout.addWidget(self.main_tab_view)

        # tab widgets
        self.first_tab = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)

        self.OME_tab = MetadataEditorTree(cam_name=str(self))

        # add tabs
        self.main_tab_view.addTab(self.first_tab, 'Main')
        if not self.mini:
            self.main_tab_view.addTab(self.OME_tab, 'OME-XML metadata')

    def _init_camera_options(self):
        self.camera_options = CameraOptions()
        self.first_tab.addWidget(self.camera_options)
        self.first_tab.setStretchFactor(0, 1)

        self.camera_options.get_param(
            CamParams.EXPERIMENT_NAME
        ).sigValueChanged.connect(
            lambda x: self.OME_tab.set_param_value(
                MetaParams.EXPERIMENT_NAME, x.value()
            )
        )

        auto_name = self.camera_options.get_param(CamParams.AUTO_NAME)
        auto_name.setOpts(visible=not self.mini)
        auto_name.sigValueChanged.connect(lambda: self.update_name(now=True))

        self.save_dir_layout = QtWidgets.QHBoxLayout()

        self.camera_options.set_param_value(CamParams.SAVE_DIRECTORY, self._directory)
        self.camera_options.directoryChanged.connect(
            lambda value: self.directory_changed(value)
        )

        save_param = self.camera_options.get_param(CamParams.SAVE_DATA)
        save_param.setOpts(enabled=not self.mini)
        save_param.setValue(self.mini)

        preview_param = self.camera_options.get_param(CamParams.PREVIEW)
        preview_param.setValue(not self.mini)
        preview_param.setOpts(enabled=not self.mini)

        self.camera_options.get_param(CamParams.DISPLAY_STATS_OPTION).setOpts(
            enabled=not self.mini
        )
        self.camera_options.get_param(CamParams.VIEW_OPTIONS).setOpts(
            visible=not self.mini
        )
        self.camera_options.get_param(CamParams.RESIZE_DISPLAY).setOpts(
            enabled=not self.mini
        )

        profiler_param = self.camera_options.get_param(CamParams.LINE_PROFILER)
        profiler_param.setOpts(enabled=not self.mini)
        profiler_param.sigStateChanged.connect(
            lambda: self.lineProfiler.show()
            if self.camera_options.get_param_value(CamParams.LINE_PROFILER)
            else self.lineProfiler.hide()
        )

        self.camera_options.setROI.connect(lambda: self.set_ROI())
        self.camera_options.resetROI.connect(lambda: self.reset_ROI())
        self.camera_options.centerROI.connect(lambda: self.center_ROI())
        self.camera_options.selectROI.connect(lambda: self.select_ROI())
        self.camera_options.selectROIs.connect(lambda: self.select_ROIs())
        self.camera_options.removeROIs.connect(lambda: self.remove_ROIs())
        # update params
        self.camera_options.paramsChanged.connect(self.update_cam)

    def _init_shortcuts(self):
        # Create the camera shortcuts widget
        self.cam_shortcuts = CameraShortcutsWidget(
            camera=self._cam,
        )

        def convinient_naming(mode: str):
            name: str = self.camera_options.get_param_value(CamParams.EXPERIMENT_NAME)

            if mode == 'exposure':
                name = naming.with_exposure(name, self._shown_exposure_ms())

            elif mode == 'index':
                # only from the start of the name
                match = re.search(r'^\d+', name)
                if match:
                    index = int(match.group())
                    index += 1
                    name = re.sub(r'^\d+', f'{index:03d}', name)
                else:
                    name = f'001_{name}'
            elif mode == 'unique_index':
                # Check if folder exists within the chosen directory
                directory = self.camera_options.get_param_value(
                    CamParams.SAVE_DIRECTORY
                )
                match = re.search(r'^\d+', name)
                if match:
                    index = 1
                    while any(
                        folder.startswith(f'{index:03d}_')
                        for folder in os.listdir(directory)
                        if os.path.isdir(os.path.join(directory, folder))
                    ):
                        index += 1
                    name = re.sub(r'^\d+', f'{index:03d}', name)
                else:
                    index = 1
                    while os.path.exists(
                        os.path.join(directory, f'{index:03d}_{name}')
                    ):
                        index += 1
                    name = f'{index:03d}_{name}'
            elif mode == 'lasers':
                # imported here: the device manager imports this module
                from microEye.hardware.mieye.devices_manager import DeviceManager

                tags = DeviceManager.instance().laser_name_tags()
                if not tags:
                    logger.info('No laser is on in both the laser and the relay.')
                name = naming.with_lasers(name, tags)

            self.camera_options.set_param_value(CamParams.EXPERIMENT_NAME, name)

        self.cam_shortcuts.exposureChanged.connect(self.setExposure)
        self.cam_shortcuts.autostretchChanged.connect(
            self.camera_options.toggleAutostretch
        )
        self.cam_shortcuts.previewChanged.connect(self.camera_options.togglePreview)
        self.cam_shortcuts.displayStatsChanged.connect(
            self.camera_options.toggleDisplayStats
        )
        self.cam_shortcuts.displayModeChanged.connect(
            lambda mode: self.camera_options.set_param_value(
                CamParams.VIEW_OPTIONS, mode
            )
        )
        self.cam_shortcuts.saveDataChanged.connect(self.camera_options.toggleSaveData)
        self.cam_shortcuts.zoomChanged.connect(self.camera_options.setZoom)
        self.cam_shortcuts.snapImage.connect(self.capture_image)
        self.cam_shortcuts.acquisitionStart.connect(self.start_free_run)
        self.cam_shortcuts.acquisitionStop.connect(self.stop)
        self.cam_shortcuts.adjustName.connect(convinient_naming)
        self.cam_shortcuts.autoNameChanged.connect(self.camera_options.toggleAutoName)
        self.cam_shortcuts.adjustROI.connect(self.roi_shortcuts)
        self.cam_shortcuts.tileWindows.connect(
            lambda idx: DisplayManager.instance().tile_displays(idx)
        )
        self.cam_shortcuts.closeAllWindows.connect(
            lambda: DisplayManager.instance().close_all_displays()
        )

    def _shown_exposure_ms(self) -> float:
        '''The exposure shown in the panel: some cameras' own ask the device.'''
        value = self.camera_options.get_param_value(CamParams.EXPOSURE)
        per_ms = {'s': 1e-3, 'ms': 1, 'us': 1e3}
        unit = getattr(self._cam, 'exposure_unit', None)
        return value / per_ms.get(unit, self.FACTOR)

    def update_name(self, now: bool = False):
        '''
        Keep the exposure and laser tags of the experiment name up to date (Auto
        Name). A name being typed is left alone, also with `now`, which skips the
        check that the field is merely open for editing.
        '''
        if self.mini or not self.camera_options.get_param_value(CamParams.AUTO_NAME):
            return
        if self._cam.acquisition:
            return  # the name of the folder being written
        param = self.camera_options.get_param(CamParams.EXPERIMENT_NAME)
        name = param.value()
        for item in param.items:
            field = item.widget
            if field.text() != name:
                return  # typed but not entered yet
            focus = QtWidgets.QApplication.focusWidget()
            if QtWidgets.QApplication.activeWindow() is None:
                # in another program: the field is still open when they come back
                focus = field.window().focusWidget()
            if focus is field and not now:
                return

        # imported here: the device manager imports this module
        from microEye.hardware.mieye.devices_manager import DeviceManager

        tags = DeviceManager.instance().laser_name_tags(quiet=True)
        new = naming.with_tags(name, self._shown_exposure_ms(), tags)
        if new != name:
            self.camera_options.set_param_value(CamParams.EXPERIMENT_NAME, new)

    def _init_context_menu(self):
        # Create the context menu
        menu = self.cam_shortcuts.create_context_menu(self.camera_options)

        def show_shortcuts(pos):
            self.cam_shortcuts.blockSignals(True)

            unit = getattr(self._cam, 'exposure_unit', 'ms')
            exposure = self._cam.getExposure()
            if unit == 's':
                exposure *= 1000
            elif unit == 'us':
                exposure /= 1000

            self.cam_shortcuts.set_exposure(
                exposure
            )

            self.cam_shortcuts.set_zoom(
                self.camera_options.get_param_value(CamParams.RESIZE_DISPLAY)
            )
            self.cam_shortcuts.set_autostretch(
                self.camera_options.get_param_value(CamParams.AUTO_STRETCH)
            )
            self.cam_shortcuts.set_preview(
                self.camera_options.get_param_value(CamParams.PREVIEW)
            )
            self.cam_shortcuts.set_display_stats(
                self.camera_options.get_param_value(CamParams.DISPLAY_STATS_OPTION)
            )
            self.cam_shortcuts.set_display_mode(
                self.camera_options.get_param_value(CamParams.VIEW_OPTIONS)
            )
            self.cam_shortcuts.set_auto_name(
                self.camera_options.get_param_value(CamParams.AUTO_NAME)
            )
            self.cam_shortcuts.set_save_data(
                self.camera_options.get_param_value(CamParams.SAVE_DATA)
            )
            self.cam_shortcuts.blockSignals(False)

            # centred over the panel, kept on the screen it opens on
            view, size = self.main_tab_view, menu.sizeHint()
            at = view.mapToGlobal(
                QtCore.QPoint((view.width() - size.width()) // 2, pos.y())
            )
            screen = QtWidgets.QApplication.screenAt(at) or view.screen()
            area = screen.availableGeometry()
            x = max(min(at.x(), area.right() - size.width()), area.left())
            menu.exec(QtCore.QPoint(x, at.y()))

        self.camera_options.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.camera_options.customContextMenuRequested.connect(show_shortcuts)

    def _init_camera_metadata(self):
        '''
        Initialize camera metadata using `self.cam.get_metadata()` dictionary.

        Keys used
        ----------
        - CHANNEL_NAME
        - DET_MANUFACTURER
        - DET_MODEL
        - DET_SERIAL
        - DET_TYPE
        - PX_SIZE
        - PY_SIZE
        '''
        meta = self.cam.get_metadata()
        self.OME_tab.set_param_value(MetaParams.CHANNEL_NAME, meta['CHANNEL_NAME'])
        self.OME_tab.set_param_value(
            MetaParams.DET_MANUFACTURER, meta['DET_MANUFACTURER']
        )
        self.OME_tab.set_param_value(MetaParams.DET_MODEL, meta['DET_MODEL'])
        self.OME_tab.set_param_value(MetaParams.DET_SERIAL, meta['DET_SERIAL'])
        self.OME_tab.set_param_value(MetaParams.DET_TYPE, meta['DET_TYPE'])
        if 'PX_SIZE' in meta:
            self.OME_tab.set_param_value(MetaParams.PX_SIZE, meta['PX_SIZE'])
        if 'PY_SIZE' in meta:
            self.OME_tab.set_param_value(MetaParams.PY_SIZE, meta['PY_SIZE'])

    def _init_camera_specific(self):
        '''
        Initialize camera specific settings.
        '''
        pass

    @property
    def cam(self):
        '''The Camera property.

        Returns
        -------
        object
            the cam property value
        '''
        return self._cam

    @cam.setter
    def cam(self, cam: miCamera):
        '''The Camera property.

        Parameters
        ----------
        cam : object
            the object to set as panel camera.
        '''
        self._cam = cam

    @property
    def buffer(self):
        '''Gets the frames Queue

        Returns
        -------
        Queue
            Frames buffer.
        '''
        if self._frames is not None:
            return self._frames
        else:
            return Queue()

    @property
    def bufferSize(self):
        '''Gets frames Queue size.

        Returns
        -------
        int
            Frames Queue size.
        '''
        if self._frames is not None:
            return self._frames.qsize()
        else:
            return 0

    @property
    def isEmpty(self) -> bool:
        '''Is frames Queue empty.

        Returns
        -------
        bool
            True if frames Queue is empty, otherwise False.
        '''
        return self._frames.empty()

    @property
    def Event(self):
        '''The acquisition job threading Event.'''
        if hasattr(self, '_acqEvent'):
            return self._acqEvent
        else:
            return None

    @Event.setter
    def Event(self, value: threading.Event):
        '''The acquisition job threading Event.'''
        if value is None:
            self._acqEvent = threading.Event()
        else:
            self._acqEvent = value

    def get_event_action(self, param: str):
        return {'name': str(param), 'type': 'action', 'event': 'Event'}

    def __str__(self):
        return f'{self.cam.name}'

    def get(self, last=False) -> np.ndarray:
        '''Gets image from frames Queue in FIFO or LIFO manner.

        Parameters
        ----------
        last : bool, optional
            Gets image from frames Queue in LIFO manner if True, by default False.

        Returns
        -------
        np.ndarray
            The image first or last in buffer.
        '''
        res = None
        if not self._frames.empty():
            if last:
                while not self.isEmpty:
                    res = self._frames.get()
            else:
                res = self._frames.get()
        else:
            res = np.random.normal(size=(256, 256))
        return res

    def setExposure(self, value: float):
        '''Sets the exposure time widget of camera

        Parameters
        ----------
        value : float
            selected exposure time
        '''
        self.camera_options.set_param_value(CamParams.EXPOSURE, value * self.FACTOR)

    def getExposure(self) -> float:
        '''Gets the exposure time from camera

        Returns
        -------
        float
            current exposure time
        '''
        return self.camera_options.get_param_value(CamParams.EXPOSURE) / self.FACTOR

    @property
    def isOpen(self) -> bool:
        '''Returns is acquisition active?

        Returns
        -------
        bool
            True if acquiring, otherwise False.
        '''
        return self.cam.acquisition

    def update_ROI(self):
        x, y, w, h = self.cam.get_roi()

        self.camera_options.set_roi_info(x, y, w, h)

    def update_cam(self, param: Optional[Parameter], param_value):
        if self._showing_readback:
            return None

        path = self.camera_options.param_tree.childPath(param)

        if path is None:
            return None

        self.cam.update_cam(param, path, param_value)

        return path

    @Slot(object)
    def show_readings(self, readings: list[dict]):
        '''Show settings read from the camera by a worker (GUI thread only).

        Parameters
        ----------
        readings : list[dict]
            One dict per setting: 'parent', 'name', 'value', and optionally
            'limits' and 'enabled'.
        '''
        self._showing_readback = True
        try:
            for prop in readings:
                try:
                    parent = prop.get('parent', CamParams.ACQ_SETTINGS)
                    parent = getattr(parent, 'value', parent)
                    param = self.camera_options.get_param(
                        '.'.join([parent, prop['name']])
                    )
                    limits = prop.get('limits')
                    if limits and list(limits) != list(param.opts.get('limits', [])):
                        param.setLimits(limits)
                    if prop['value'] != param.value():
                        param.setValue(prop['value'])
                    enabled = prop.get('enabled')
                    if enabled is not None and enabled != param.opts.get(
                        'enabled', True
                    ):
                        param.setOpts(enabled=enabled)
                except Exception:
                    logging.getLogger(__name__).exception(
                        'Error showing setting %s', prop.get('name', 'unknown')
                    )

            self.refresh_exposure()
            self.refresh_framerate()
        finally:
            self._showing_readback = False

    def refresh_framerate(self, value=None):
        pass

    def set_ROI(self):
        '''Sets the ROI for the slected camera'''
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot set ROI while acquiring images!'
            )
            return  # if acquisition is already going on

        self.cam.set_roi(*self.get_ROI())

        self.update_ROI()
        self.refresh_framerate()

    def reset_ROI(self):
        '''Resets the ROI for the slected camera'''
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot reset ROI while acquiring images!'
            )
            return  # if acquisition is already going on

        self.cam.reset_roi()

        self.update_ROI()
        self.refresh_framerate()

    def center_ROI(self):
        '''Sets the x, y values for a centered ROI'''
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot center ROI while acquiring images!'
            )
            return  # if acquisition is already going on

        _, _, roi_width, roi_height = self.get_ROI()

        x = (int(self.cam.width) - roi_width) // 2
        y = (int(self.cam.height) - roi_height) // 2

        self.camera_options.set_roi_info(x, y, roi_width, roi_height)

        self.set_ROI()

    def select_ROI(self):
        '''
        Opens a dialog to select a ROI from the last image.
        '''
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot set ROI while acquiring images!'
            )
            return  # if acquisition is already going on

        if self.acq_job is not None:
            try:

                def work_func(**kwargs):
                    try:
                        image = uImage(self.acq_job.frame.image)

                        image.equalizeLUT(nLUT=True)

                        scale_factor = get_scaling_factor(image.height, image.width)

                        selector = MultiRectangularROISelector.get_selector(
                            image._view, scale_factor, max_rois=1
                        )
                        # if old_rois:
                        #     selector.rois = old_rois

                        rois = selector.select_rectangular_rois()

                        rois = convert_rois_to_pos_size(rois)

                        if len(rois) > 0:
                            return rois[0]
                        else:
                            return None
                    except Exception:
                        traceback.print_exc()
                        return None

                def done(result: list):
                    if result is not None:
                        # x, y, w, h = result
                        self.camera_options.set_roi_info(*result)

                self.worker = QThreadWorker(work_func)
                self.worker.signals.result.connect(done)
                # Execute
                self._threadpool.start(self.worker)
            except Exception:
                traceback.print_exc()

    def select_ROIs(self):
        '''
        Opens a dialog to select multiple ROIs from the last image.
        '''
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot set ROI while acquiring images!'
            )
            return  # if acquisition is already going on

        if self.acq_job is not None:
            try:

                def work_func(**kwargs):
                    try:
                        image = uImage(self.acq_job.frame.image)

                        image.equalizeLUT(nLUT=True)

                        scale_factor = get_scaling_factor(image.height, image.width)

                        selector = MultiRectangularROISelector.get_selector(
                            image._view, scale_factor, max_rois=4, one_size=True
                        )

                        old_rois = self.camera_options.get_export_rois()

                        if len(old_rois) > 0:
                            old_rois = convert_pos_size_to_rois(old_rois)
                            selector.rois = old_rois

                        rois = selector.select_rectangular_rois()

                        rois = convert_rois_to_pos_size(rois)

                        if len(rois) > 0:
                            return rois
                        else:
                            return None
                    except Exception:
                        traceback.print_exc()
                        return None

                def done(results: list[list]):
                    rois_param = self.camera_options.get_param(CamParams.EXPORTED_ROIS)
                    rois_param.clearChildren()

                    if results is not None:
                        for x, y, w, h in results:
                            self.camera_options.add_param_child(
                                CamParams.EXPORTED_ROIS,
                                {
                                    'name': 'ROI 1',
                                    'type': 'str',
                                    'readonly': True,
                                    'removable': True,
                                    'value': f'{x}, {y}, {w}, {h}',
                                },
                            )

                self.worker = QThreadWorker(work_func)
                self.worker.signals.result.connect(done)
                # Execute
                self._threadpool.start(self.worker)
            except Exception:
                traceback.print_exc()

    def remove_ROIs(self):
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot set ROI while acquiring images!'
            )
            return

        rois_param = self.camera_options.get_param(CamParams.EXPORTED_ROIS)
        rois_param.clearChildren()

    def get_ROI(self) -> tuple[int, int, int, int]:
        '''Gets the ROI for the selected camera.

        Returns
        -------
        tuple[int, int, int, int]
            The ROI as (x, y, width, height).
        '''
        return self.camera_options.get_roi_info()

    def roi_shortcuts(self, fov: float, single: bool, software: bool):
        '''
        Sets the ROI for the camera using the selected FOV and mode.

        Parameters
        ----------
        fov : float
            The field of view to set in microns.
        single : bool
            True if single view, False if dual view.
        software : bool
            True if software ROI, False if hardware ROI.
        '''
        if self.cam.acquisition:
            QtWidgets.QMessageBox.warning(
                self, 'Warning', 'Cannot set ROI while acquiring images!'
            )
            return

        rois_param = self.camera_options.get_param(CamParams.EXPORTED_ROIS)
        rois_param.clearChildren()

        pixel_size = self.OME_tab.get_param_value(MetaParams.PX_SIZE) / 1000
        width = self._cam.getWidth()
        height = self._cam.getHeight()

        if single:
            x = int((width - fov // pixel_size) / 2)
            y = int((height - fov // pixel_size) / 2)
            w = h = int(fov // pixel_size)
        else:  # dual view cnetered in each half of the camera
            x = int((width - 2 * fov / pixel_size) / 4)
            w = width - 2 * x
            y = int((height - fov // pixel_size) / 2)
            h = int(fov // pixel_size)

        if not software:
            self.reset_ROI()
            QtCore.QThread.msleep(250)  # wait for the camera to update the ROI

            self.camera_options.set_param_value(CamParams.ROI_X, x)
            self.camera_options.set_param_value(CamParams.ROI_Y, y)
            self.camera_options.set_param_value(CamParams.ROI_WIDTH, w)
            self.camera_options.set_param_value(CamParams.ROI_HEIGHT, h)

            self.set_ROI()

            x, y, w, h = self.get_ROI()

            rois = [
                (x if software else 0, y if software else 0, h, h),
                (h + 3 * x if software else h + 2 * x, y if software else 0, h, h),
            ]

            for roi in rois:
                self.camera_options.add_param_child(
                    CamParams.EXPORTED_ROIS,
                    {
                        'name': 'ROI 1',
                        'type': 'str',
                        'readonly': True,
                        'removable': True,
                        'value': f'{roi[0]}, {roi[1]}, {roi[2]}, {roi[3]}',
                    },
                )
        elif single and software:
            self.camera_options.add_param_child(
                CamParams.EXPORTED_ROIS,
                {
                    'name': 'ROI 1',
                    'type': 'str',
                    'readonly': True,
                    'removable': True,
                    'value': f'{x}, {y}, {w}, {h}',
                },
            )
        elif not single and software:
            rois = [
                (x, y, h, h),
                (h + 3 * x, y, h, h),
            ]

            for roi in rois:
                self.camera_options.add_param_child(
                    CamParams.EXPORTED_ROIS,
                    {
                        'name': 'ROI 1',
                        'type': 'str',
                        'readonly': True,
                        'removable': True,
                        'value': f'{roi[0]}, {roi[1]}, {roi[2]}, {roi[3]}',
                    },
                )

    def get_meta(self):
        return self.camera_options.get_json()

    def getAcquisitionJob(self, **kwargs) -> AcquisitionJob:
        save = kwargs.get('save', self.camera_options.isSaveData)
        if save and not self._save_prefix:  # a z-stack stays in one folder
            self.update_name(now=True)
        self._save_path = os.path.join(
            self._directory,
            self.camera_options.get_param_value(CamParams.EXPERIMENT_NAME) + '\\',
        )
        self.Event = kwargs.get('event')

        extra_kwargs = {
            # Camera
            'name': self._cam.name,
            'exposure': self.getExposure(),
            'bytes_per_pixel': self._cam.bytes_per_pixel,
            # Acquisition
            'frames': kwargs.get(
                'frames', self.camera_options.get_param_value(CamParams.FRAMES)
            ),
            'prefix': self._save_prefix,
            'save': save,
            'is_dark_cal': self.camera_options.isDarkCalibration,

            'rois': self.camera_options.get_export_rois(),
            'seperate_rois': self.camera_options.get_param_value(
                CamParams.EXPORT_ROIS_SEPERATE
            ),
            'flip_rois': self.camera_options.get_param_value(
                CamParams.EXPORT_ROIS_FLIPPED
            ),
            # Metadata
            'meta_file': self.get_meta(),
            'meta_func': self.OME_tab.gen_OME_XML
            if self.camera_options.isFullMetadata
            else self.OME_tab.gen_OME_XML_short,
            'full_tif_meta': self.camera_options.isFullMetadata,
            # Zarr
            'Zarr': not self.camera_options.isTiff,
            # Tiff
            'biggTiff': self.camera_options.isBiggTiff,
        }
        extra_kwargs['s_event' if save else 'c_event'] = self.Event

        return AcquisitionJob(
            self._temps,
            self._buffer,
            self._frames,
            self._save_path,
            self._cam.getHeight(),
            self._cam.getWidth(),
            **extra_kwargs,
        )

    @Slot(str)
    def directory_changed(self, value: str):
        '''Slot for directory changed signal'''
        if len(value) > 0:
            self._directory = value

    def start_free_run(self, param=None, Prefix='', Event=None):
        '''
        Starts free run acquisition mode

        Parameters
        ----------
        param : Parameter
            the parameter that was activated.
        Prefix : str
            an extra prefix added to the image stack file name.
        '''
        if self._cam.acquisition:
            return  # if acquisition is already going on
        if self.is_busy():
            if Event is not None:
                Event.set()  # a waiting protocol or scan does not hang
            return

        self._save_prefix = Prefix
        self.acq_job = self.getAcquisitionJob(event=Event)

        self._cam.acquisition = True  # set acquisition flag to true

        # start both capture and display workers
        self.start_all_workers()

    def capture_image(self):
        if self._cam.acquisition or self.is_busy():
            return  # if acquisition is already going on

        self.acq_job = self.getAcquisitionJob(frames=1, event=None, save=False)

        self._cam.acquisition = True  # set acquisition flag to true

        # start both capture and display workers
        self.start_all_workers()

    def stop(self):
        if self.acq_job is not None:
            self.acq_job.c_event.set()
        # set stop acquisition workers flag to true
        if self.acq_job is not None:
            self.acq_job.stop_threads = True

    def is_busy(self) -> bool:
        '''True while the last job's capture, display or save thread still runs.

        The capture thread clears `acquisition` before display and save have
        emptied their queues; a job started then got no save thread and saved
        no images.
        '''
        busy = any(
            worker is not None and not worker.is_set()
            for worker in (self.c_worker, self.d_worker, self.s_worker)
        )
        if busy:
            logger.warning(
                '%s: still saving the last acquisition; not started.', self._cam.name
            )
        return busy

    def start_all_workers(self):
        '''
        Starts all workers
        '''
        job = self.acq_job  # the finished signals arrive later, on the GUI thread

        self._buffer.queue.clear()
        self._temps.queue.clear()
        self._frames.queue.clear()
        self.time = QDateTime.currentDateTime()

        # Pass the display function to be executed
        if self.d_worker is None or self.d_worker.is_set():
            self.d_worker = QThreadWorker(cam_display, self.acq_job, self)

            self.d_worker.signals.finished.connect(lambda: job.setDone(1, True))
            # Execute
            self.d_worker.setAutoDelete(True)
            self._threadpool.start(self.d_worker)

        # Pass the save function to be executed
        if not self.mini:
            if self.s_worker is None or self.s_worker.is_set():
                self.s_worker = QThreadWorker(cam_save, self.acq_job)
                self.s_worker.setAutoDelete(True)
                # Execute
                self._threadpool.start(self.s_worker)

        #  Pass the capture function to be executed
        if self.c_worker is None or self.c_worker.is_set():
            # Any other args, kwargs are passed to the run function
            self.c_worker = QThreadWorker(self.cam_capture, *self.getCaptureArgs())
            self.c_worker.signals.finished.connect(lambda: job.setDone(0, True))
            self.c_worker.setAutoDelete(True)
            # Execute
            self._threadpool.start(self.c_worker)

    def updateInfo(self):
        if isinstance(self.acq_job, AcquisitionJob):
            self.camera_options.set_param_value(
                CamParams.TEMPERATURE, f'T {self._cam.temperature:.2f} °C'
            )
            self.camera_options.set_param_value(
                CamParams.CAPTURE_STATS,
                (
                    f'Capture {self.acq_job.frames_captured}/{self.acq_job.frames} '
                    + f'{self.acq_job.frames_captured / self.acq_job.frames:.2%} '
                    + f'| {self.acq_job.capture_time:.2f} ms'
                ),
            )
            self.camera_options.set_param_value(
                CamParams.DISPLAY_STATS,
                f'Display {self._buffer.qsize()} | {self.acq_job.display_time:.2f} ms',
            )
            self.camera_options.set_param_value(
                CamParams.SAVE_STATS,
                f'Save {self._frames.qsize():d} | {self.acq_job.save_time:.2f} ms ',
            )

    def getCaptureArgs(self) -> list:
        '''User specific arguments to be passed to the parallelized
        Camera_Panel.cam_capture function.

        Example
        ------
        check child panels (vimba, ueye or thorlabs)

        Returns
        -------
        list
            list of args to be passed in order to
            Camera_Panel.cam_capture function.

        Raises
        ------
        NotImplementedError
            Has to be implemented by the use in child class.
        '''
        args = []
        raise NotImplementedError('The getCaptureArgs function is not implemented yet.')

    def cam_capture(self, *args, **kwargs):
        '''User specific implemented logic for frame capture
        from a miCamera adapter.

        Example
        ------
        check child panels (vimba, ueye or thorlabs)

        Raises
        ------
        NotImplementedError
            Has to be implemented by the use in child class.
        '''
        raise NotImplementedError('The cam_capture function is not implemented yet.')

    def dispose(self):
        '''Clean up resources used by the camera panel.'''
        pass


def cam_save(params: AcquisitionJob, **kwargs):
    '''Save function executed by the save worker thread.

    Saves the acquired frames using the config in AcquisitionJob
    with a csv file containing the sensor temp for each frame.

    Parameters
    ----------
    params : AcquisitionJob
        class holding cross-thread info required for an Acquisition Job.
    '''
    try:
        while True:
            # save in case frame stack is not empty
            if not params.save_queue.empty():
                # for save time estimations
                save_time = QDateTime.currentDateTime()

                # get frame and temp to save from bottom of stack
                frame, temp = params.save_queue.get()

                if params.frames_saved < params.frames:
                    # opens csv file and appends sensor temp and close
                    params.addTemp(temp)
                    # adds dark frame for camera calibration if needed
                    params.addDarkFrame(frame)
                    # saves frame to storage
                    params.addFrame(frame)

                # for save time estimations
                with params.lock:
                    params.save_time = save_time.msecsTo(QDateTime.currentDateTime())

                params.frames_saved += 1

            QtCore.QThread.usleep(100)
            # Flag that ends the loop
            if (
                params.save_queue.empty()
                and params.stop_threads
                and params.display_done
            ):
                logger.info('Save thread break.')
                break
    except Exception:
        traceback.print_exc()
    finally:
        params.s_event.set()
        params.finalize()
        logger.info('Save thread finally finished.')


def display_frame(
    camp: Camera_Panel,
    name,
    frame: Union[uImage, np.ndarray],
):
    '''Helper to display a single frame.'''
    if isinstance(frame, uImage):
        frame = frame._image

    thresholds, hist, cdf = fast_autolevels_opencv(
        frame, levels=camp.camera_options.isAutostretch
    )

    # cv2.imshow(name, frame)
    DisplayManager.instance().image_update_signal.emit(
        name,
        frame,
        {
            'aspect_ratio': 1.0,
            'width': frame.shape[1],
            'height': frame.shape[0],
            'show_stats': camp.camera_options.isDisplayStats,
            'autoLevels': camp.camera_options.isAutostretch,
            'show_crosshair': camp.camera_options.isCrosshair,
            'isSingleView': camp.camera_options.isSingleView,
            'isROIsView': camp.camera_options.isROIsView,
            'isOverlaidView': camp.camera_options.isOverlaidView,
            'plot_type': camp.camera_options.isHistogramPlot,
            'threshold': thresholds,
            'plot': hist if camp.camera_options.isHistogramPlot else cdf,
            'bit_depth': camp.camera_options.get_param_value(CamParams.BIT_DEPTH),
        },
    )


def update_histogram_and_display(params: AcquisitionJob, camp: Camera_Panel):
    '''
    Update histogram and display based on camera options.

    Parameters
    ----------
    params : AcquisitionJob
        Class holding cross-thread info required for an Acquisition Job.
    camp : Camera_Panel
        The camera panel to display data.
    '''

    # def process_frame(frame: uImage, region=None, zoom=None):
    #     '''Helper to process a single frame.'''
    #     frame.equalizeLUT(region, camp.camera_options.isNumpyLUT)

    #     return frame

    if camp.camera_options.isSingleView or (
        camp.camera_options.isROIsView and len(params.rois) == 0
    ):
        display_frame(camp, params.name, params.frame)

    elif camp.camera_options.isROIsView:
        overlaid = len(params.rois) == 2 and camp.camera_options.isOverlaidView
        flipped = camp.camera_options.isFlippedROIsView

        images: list[uImage] = []
        for idx, roi in enumerate(params.rois):
            uimage = uImage(
                params.frame.image[roi[1] : roi[1] + roi[3], roi[0] : roi[0] + roi[2]]
            )
            if idx > 0 and flipped:
                uimage.image = np.fliplr(uimage.image)
            images.append(uimage)
            if not overlaid:
                display_frame(camp, f'ROI {idx + 1}', uimage)

        if overlaid:
            # Create a blank image with the same shape as the original frame
            overlaid_img = np.zeros(
                images[0]._image.shape[:2] + (3,), dtype=params.frame.image.dtype
            )
            colors = camp.camera_options.dualViewColors
            overlaid_img[..., colors[0]] = images[0]._image
            overlaid_img[..., colors[1]] = images[1]._image
            display_frame(camp, params.name + ' (ROIs Overlaid)', overlaid_img)
    else:
        left, right = params.frame.hsplitView()

        if camp.camera_options.isOverlaidView:
            overlaid_img = np.zeros(
                left._image.shape[:2] + (3,), dtype=left._image.dtype
            )
            colors = camp.camera_options.dualViewColors
            overlaid_img[..., colors[0]] = left._image
            overlaid_img[..., colors[1]] = right._image
            display_frame(camp, params.name + ' (Overlaid)', overlaid_img)
        else:
            display_frame(camp, params.name + ' (Left)', left)
            display_frame(camp, params.name + ' (Right)', right)


def cam_display(params: AcquisitionJob, camp: Camera_Panel, **kwargs):
    '''Display function executed by the display worker.

    Processes the acquired frame, displays it, and sends it to the save
    stack.

    Parameters
    ----------
    params : AcquisitionJob
        class holding cross-thread info required for an Acquisition Job.
    camp : Camera_Panel
        the camera panel to display data.
    '''
    try:
        time = QDateTime.currentDateTime()

        # Continuous image display
        while True:
            # proceed only if the buffer is not empty
            if not params.display_queue.empty():
                # for display time estimations
                with params.lock:
                    params.display_time = time.msecsTo(QDateTime.currentDateTime())
                    time = QDateTime.currentDateTime()

                    # reshape image into proper shape
                    # (height, width, bytes per pixel)
                    params.frame = uImage.fromBuffer(
                        params.display_queue.get(),
                        params.cam_height,
                        params.cam_width,
                        params.bytes_per_pixel,
                    )

                    # add to saving stack
                    if params.save:
                        if not camp.mini:
                            params.save_queue.put(
                                (params.frame.image, params.temp_queue.get())
                            )
                        else:
                            params.save_queue.put(params.frame.image)

                    if camp.camera_options.isPreview:
                        if camp.camera_options.isLineProfiler:
                            camp.lineProfiler.imageUpdate.emit(params.frame._image)

                        update_histogram_and_display(params, camp)

            QtCore.QThread.usleep(100)
            # Flag that ends the loop
            if (
                params.stop_threads
                and params.display_queue.empty()
                and params.capture_done
            ):
                logger.info('Display thread break.')
                break
    except Exception:
        traceback.print_exc()
    finally:
        logger.info('Display thread finally finished.')
