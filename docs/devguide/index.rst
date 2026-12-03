OpenStereo 3 developer guide
============================

OpenStereo is a program for the analysis of orientation data in structural
geology: stereonets, density contours, fabric and rose diagrams, a 3-D
view, fault-slip analysis and paleostress inversion. Version 3 is a rewrite
of the wxPython (2010) and PyQt5 (OpenStereo 2) versions, built on Python,
numpy, matplotlib and PySide6.

This guide is for people who want to **read, change or extend the code**. It
describes how the program is organised, what each module does, how the
graphical interface is built and how to write a plugin. It describes version
|release|. The user's manual is a separate document; the scientific
conventions are in :doc:`conventions`.

.. list-table::
   :widths: 25 75

   * - New to the code?
     - Start with :doc:`getting-started` and :doc:`architecture`.
   * - Want to add a feature?
     - Read :doc:`plugins`: most new features should be plugins. The worked
       example is in :doc:`plugin-tutorial`.
   * - Working on the interface?
     - :doc:`gui` explains the window, the controller and its signals, the
       property editor and the mouse modes of the stereonet.
   * - Looking for a function?
     - :doc:`api/index` (generated from the docstrings) and the table of
       modules in :doc:`core`.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   getting-started
   architecture
   core
   project-model
   plotting
   gui
   figures
   plugins
   plugin-tutorial
   conventions
   i18n
   testing-release
   api/index
