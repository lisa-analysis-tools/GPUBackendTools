Stage Timer
~~~~~~~~~~~

:mod:`gpubackendtools.stagetimer` measures how long the named stages of a computation take. It
works in the same way for every package of the family, on the CPU, on a GPU and with JAX.

.. code-block:: python

    from gpubackendtools.stagetimer import report, set_mode, stage

    set_mode("on")
    for _ in range(100):
        with stage("likelihood"):
            with stage("response"):
                ...
            with stage("inner product"):
                ...
    print(report())

A stage that opens inside another one belongs to it, also when it is in a function of another
package. The table shows it so (the numbers are an example)::

    stage timing: seconds on the host, without a wait for the GPUs
         seconds    share     calls        each  stage
          12.300  100.0 %       100     0.12300  likelihood
           9.840   80.0 %       100     0.09840    response
           1.230   10.0 %       100     0.01230    inner product
           1.230   10.0 %                          (rest)

One switch serves the whole process:

.. list-table::
   :header-rows: 1

   * - Value
     - What a stage measures
     - What it costs
   * - ``"off"`` (at the start)
     - nothing
     - less than half a microsecond
   * - ``"on"``
     - The time on the host. A GPU works while the host goes on, so the time of a kernel counts
       for the stage in which somebody waits for its result.
     - two or three microseconds
   * - ``"exact"``
     - The time with that of its own kernels: every stage waits for the GPUs when it opens and
       when it closes.
     - The host and the GPUs no longer work at the same time.

The switch does not change any result. The waiting is done by the backends that are loaded, with
:meth:`~gpubackendtools.gpubackendtools.Backend.synchronize`. A process that uses several GPUs has
to name them, once: ``set_devices([0, 1])``. A new kind of backend that returns before its work is
done overrides that method.

When the switch was on, the table is printed when the process ends.
:func:`~gpubackendtools.stagetimer.summary` gives the same numbers as a dictionary.

:class:`~gpubackendtools.stagetimer.StageTimer` is for a piece of work that always reports its
times in the log, such as one proposal of a sampler. It has an entry for each name and measures
with the switch off, too. With the switch on, its stages are part of the table as well.

The module started as the timer that Maria Rosell wrote for the TDI-on-the-fly response of
lisatools.

.. automodule:: gpubackendtools.stagetimer
   :no-index:

.. autofunction:: gpubackendtools.stagetimer.stage

.. autofunction:: gpubackendtools.stagetimer.set_mode

.. autofunction:: gpubackendtools.stagetimer.get_mode

.. autofunction:: gpubackendtools.stagetimer.set_first_mode

.. autofunction:: gpubackendtools.stagetimer.set_devices

.. autofunction:: gpubackendtools.stagetimer.wait

.. autofunction:: gpubackendtools.stagetimer.add

.. autofunction:: gpubackendtools.stagetimer.report

.. autofunction:: gpubackendtools.stagetimer.summary

.. autofunction:: gpubackendtools.stagetimer.reset

.. autofunction:: gpubackendtools.stagetimer.report_on_sigterm

.. autoclass:: gpubackendtools.stagetimer.StageTimer
    :members:
