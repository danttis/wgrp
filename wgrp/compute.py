from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from wgrp.base_functions import Parameters
from wgrp.wgrp_functions import ic_wgrp, qwgrp

FORMALISM = Parameters().FORMALISM
INTERVENTION_TYPE = Parameters().INTERVENTION_TYPE

def _root_mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def bootstrap_sample(parameters):
    """
    Generates random time series of failures using the wgrp model parameters.

    This function uses the parameters alpha, beta, and q from the wgrp model to simulate failure series. 
    For each sample, the `qwgrp` function is called to calculate the failure times, which are stored in a sample matrix.

    Parameters (dict):
        Dictionary containing the following parameters required for series generation:
            nSamples (int): number of samples to be generated.
            nInterventions (int): number of interventions in each sample.
            a (float): value of the alpha parameter for the wgrp model.
            b (float): value of the beta parameter for the wgrp model.
            q (float): value of the q parameter for the wgrp model.
            propagations (int) or (list): number of propagations to be performed.
            previousVirtualAge (int): initial previous virtual age of accumulated failures.
            cumulativeFailureCount (int): cumulative count of failures.
            timesPredictFailures (float): prediction time for future failures.

    Returns(dict):
        Dictionary with the following keys:
        sample_matrix: matrix (numpy array) with failure times for each sample, where each row represents a sample
          and each column represents an intervention.
        events_in_the_future_tense: list of mean times for predicted failures.

    Example:
    --------
    ```
    parameters = {
        'nSamples': 100,
        'nInterventions': 10,
        'a': 0.5,
        'b': 1.5,
        'q': 0.2,
        'propagations': 5,
        'previousVirtualAge': 10,
        'cumulativeFailureCount': 0,
        'timesPredictFailures': 20
    }
    result = bootstrap_sample(parameters)
    ```
    References:
    - Ferreira RJ, Firmino PRA, Cristino CT (2015):
    A Mixed Kijima Model Using the Weibull-Based Generalized Renewal Processes.
    PLoS ONE, 10(7), e0133772. https://doi.org/10.1371/journal.pone.0133772
    """
    n_samples = parameters['nSamples']
    n_interventions = parameters['nInterventions']
    sample_matrix = np.zeros((n_samples, n_interventions))
    

    for i in range(0, n_samples):
        sample = qwgrp(
            n=n_interventions,
            a=parameters['a'],
            b=parameters['b'],
            q=parameters['q'],
            propagations=parameters['propagations'],
            reliabilities=None,
            failures_predict_count=True,
            previous_virtual_age=parameters['previousVirtualAge'],
            cumulative_failure_count=parameters['cumulativeFailureCount'],
            times_predict_failures=parameters['timesPredictFailures']
        )

        sample_matrix[i, :] = sample['times']
        times_predict_failures = sample['timesFailutesMeans']

    return {'sample_matrix': sample_matrix, 'events_in_the_future_tense': times_predict_failures}


def accumulate_values(sequence):
    """
    Computes the cumulative sum of a sequence of numbers.

    Parameters:
    sequence (iterable): A sequence (e.g., list, tuple) of numerical values to be accumulated.

    Returns:
    list: A list containing the accumulated sums. Each element corresponds to the sum of the values in the sequence up to that index.

    Example:
    >>> accumulate_values([1, 2, 3, 4])
    [1, 3, 6, 10]
    """
    accumulated = 0
    accumulated_values = []

    for value in sequence:
        accumulated += value
        accumulated_values.append(accumulated)

    return accumulated_values


def _simulate_forward_times(
    a,
    b,
    q,
    propagations,
    previous_virtual_age,
    n_forecasts,
    n_samples,
    random_state=0,
):
    """
    Forward simulation of the next `n_forecasts` interventions, conditioned on
    the current (virtual) age of the system.

    Each sample starts from `previous_virtual_age` -- the virtual age left by
    the last observed intervention -- and draws the next interarrival times
    via the WGRP inverse transform (Eq. 12 of Ferreira et al., 2015), updating
    the virtual age with the given propagations. This is the standard GRP
    forecasting scheme (Yanez et al., 2002; Ferreira et al., 2015), as opposed
    to re-simulating the whole history and cherry-picking the closest paths.

    Parameters:
        a, b, q (float): Fitted WGRP parameters.
        propagations (list of float): Mixed Kijima coefficient of each of the
            `n_forecasts` future interventions.
        previous_virtual_age (float): Virtual age of the system right after
            the last observed intervention.
        n_forecasts (int): Number of future interventions to simulate.
        n_samples (int): Number of simulated paths.
        random_state (int or None): Seed of the random generator (the user
            controls reproducibility; `None` lets the sampling vary).

    Returns:
        numpy.ndarray: Matrix of shape (n_samples, n_forecasts) with the
        simulated times between interventions.

    References:
        - Yanez M, Joglar F, Modarres M (2002):
        Generalized renewal process for analysis of repairable systems with limited
        failure experience. Reliability Engineering & System Safety, 77(2), 167-180.
        https://doi.org/10.1016/S0951-8320(02)00044-3
        - Ferreira RJ, Firmino PRA, Cristino CT (2015):
        A Mixed Kijima Model Using the Weibull-Based Generalized Renewal Processes.
        PLoS ONE, 10(7), e0133772. https://doi.org/10.1371/journal.pone.0133772

    Examples:
        >>> tbes = _simulate_forward_times(10, 2, 0.5, [1, 1], 5, 2, 3, random_state=1)
        >>> tbes.shape
        (3, 2)
    """
    if random_state is not None:
        np.random.seed(random_state)

    tbes = np.zeros((n_samples, n_forecasts))
    for i in range(n_samples):
        tbes[i] = qwgrp(
            n=n_forecasts,
            a=a,
            b=b,
            q=q,
            propagations=propagations,
            reliabilities=None,
            previous_virtual_age=previous_virtual_age,
        )['times']
    return tbes


def _validate_quantiles(quantiles):
    """
    Validate a pair of prediction quantiles.

    Args:
        quantiles (sequence of 2 float): The lower and upper quantiles of the
            desired prediction interval, in any order (e.g. `(0.025, 0.975)`
            for a 95% interval or `(0.05, 0.95)` for a 90% one). Each value
            must lie in `(0, 1)` and the two must be distinct.

    Returns:
        tuple of float: The validated pair as `(lower, upper)`.

    Raises:
        ValueError: If `quantiles` is not a pair of distinct probabilities
            strictly between 0 and 1.

    Examples:
        >>> _validate_quantiles((0.975, 0.025))
        (0.025, 0.975)
        >>> _validate_quantiles([0.05, 0.95])
        (0.05, 0.95)
    """
    try:
        lower, upper = sorted(float(q) for q in quantiles)
    except (TypeError, ValueError) as err:
        raise ValueError(
            'quantiles must be exactly two probabilities in (0, 1), '
            'e.g. (0.025, 0.975) for a 95% prediction interval.'
        ) from err

    if not (0 < lower < upper < 1):
        raise ValueError(
            'quantiles must be two distinct probabilities strictly '
            f'between 0 and 1, got {lower} and {upper}.'
        )
    return lower, upper


def _isotonic_regression_fit(x, y):
    """
    Least-squares isotonic regression of `y` on `x` (Pool-Adjacent-Violators).

    Returns the fitted values at the observed `x` positions: the best
    non-decreasing-in-`x` approximation of `y` in the least-squares sense.

    Parameters:
        x (array-like): Regressor values.
        y (array-like): Response values, one per `x`.

    Returns:
        numpy.ndarray: Fitted values, same length as `y`.

    References:
        - Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD (1972):
        Statistical Inference under Order Restrictions. Wiley, New York.
        - Robertson T, Wright FT, Dykstra RL (1988):
        Order-Restricted Statistical Inference. Wiley, New York.

    Examples:
        >>> _isotonic_regression_fit([1, 2, 3], [1.0, 2.0, 3.0]).tolist()
        [1.0, 2.0, 3.0]
        >>> _isotonic_regression_fit([1, 2, 3], [3.0, 1.0, 2.0]).tolist()
        [2.0, 2.0, 2.0]
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    ys = y[order]

    sums = []
    counts = []
    for yi in ys:
        sums.append(yi)
        counts.append(1)
        # pool the last block with its predecessor while the means decrease
        while len(sums) > 1 and sums[-2] / counts[-2] > sums[-1] / counts[-1]:
            sums[-1] += sums.pop(-2)
            counts[-1] += counts.pop(-2)

    fitted_sorted = np.repeat(
        np.array(sums) / np.array(counts), counts
    )
    fitted = np.empty_like(fitted_sorted)
    fitted[order] = fitted_sorted
    return fitted


def _cumulative_forecast_times(
    x=None,
    bootstrap_sample=None,
    conditional_means=None,
    parameters=None,
    probability_of_failure=0,
    top_n_series=3,
    quantiles=(0.025, 0.975),
    conditional_trajectory=None,
    conditional_forecast=None,
):
    lower_quantile, upper_quantile = _validate_quantiles(quantiles)
    quantiles = [upper_quantile, lower_quantile]
    percentis = [i/100 for i in range(1, 100)]
    quantiles.extend(percentis)

    cum_x = None
    lwd = {}
    lty = {}
    rq_x = None
    cum_q = None

    if probability_of_failure:
        n_probability_of_the_not_failing = (
            1
            - qwgrp(
                int(probability_of_failure),
                parameters['a'],
                parameters['b'],
                parameters['q'],
                parameters['propagations'],
            )['times']
        )
    else:
        n_probability_of_the_not_failing = 0

    if parameters['reliabilities'] is not None:
        rq_x = qwgrp(
            parameters['parameters']['nInterventions'],
            parameters['a'],
            parameters['b'],
            parameters['q'],
            parameters['propagations'],
            parameters['parameters']['reliabilities'],
        )['times']
        # print("passou")
        lwd['quantile'] = 4
        lty['quantile'] = 2
        cum_q = np.zeros(len(parameters['reliabilities']))
        cum_q[0] = rq_x[0]
        for i in range(1, len(parameters['reliabilities'])):
            cum_q[i] = cum_q[i - 1] + rq_x[i]

    n_cm = len(conditional_means['mean']) if conditional_means else 0
    cum_cm = None
    ql = None
    qu = None
    qc = None
    qn = None

    if n_cm > 0:   # aqui
        cum_cm = np.zeros(n_cm)
        ql = np.zeros(n_cm)
        qu = np.zeros(n_cm)
        qc = np.zeros(n_cm)
        qn = np.zeros(n_cm)

        cum_cm[0] = conditional_means['mean'][0]
        ql[0] = qwgrp(
            1,
            parameters['a'],
            parameters['b'],
            parameters['q'],
            [parameters['propagations'][0]],
            reliabilities=[quantiles[0]],
            previous_virtual_age=parameters['previousVirtualAge'],
        )['times'][0]
        qu[0] = qwgrp(
            1,
            parameters['a'],
            parameters['b'],
            parameters['q'],
            [parameters['propagations'][0]],
            reliabilities=[quantiles[1]],
            previous_virtual_age=parameters['previousVirtualAge'],
        )['times'][0]
        qc[0] = qwgrp(
            1,
            parameters['a'],
            parameters['b'],
            parameters['q'],
            [parameters['propagations'][0]],
            reliabilities=[quantiles[2]],
            previous_virtual_age=parameters['previousVirtualAge'],
        )['times'][0]
        qn[0] = qwgrp(
            1,
            parameters['a'],
            parameters['b'],
            parameters['q'],
            [parameters['propagations'][0]],
            reliabilities=[quantiles[3]],
            previous_virtual_age=parameters['previousVirtualAge'],
        )['times'][0]

        for i in range(1, n_cm):
            ql[i] = (
                cum_cm[i - 1]
                + qwgrp(
                    1,
                    parameters['a'],
                    parameters['b'],
                    parameters['q'],
                    [parameters['propagations'][i]],
                    reliabilities=[quantiles[0]],
                    previous_virtual_age=conditional_means['virtualAges'][
                        i - 1
                    ],
                )['times'][0]
            )
            qu[i] = (
                cum_cm[i - 1]
                + qwgrp(
                    1,
                    parameters['a'],
                    parameters['b'],
                    parameters['q'],
                    [parameters['propagations'][i]],
                    reliabilities=[quantiles[1]],
                    previous_virtual_age=conditional_means['virtualAges'][
                        i - 1
                    ],
                )['times'][0]
            )
            qc[i] = (
                cum_cm[i - 1]
                + qwgrp(
                    1,
                    parameters['a'],
                    parameters['b'],
                    parameters['q'],
                    [parameters['propagations'][i]],
                    reliabilities=[quantiles[2]],
                    previous_virtual_age=conditional_means['virtualAges'][
                        i - 1
                    ],
                )['times'][0]
            )
            qn[i] = (
                cum_cm[i - 1]
                + qwgrp(
                    1,
                    parameters['a'],
                    parameters['b'],
                    parameters['q'],
                    [parameters['propagations'][i]],
                    reliabilities=[quantiles[3]],
                    previous_virtual_age=conditional_means['virtualAges'][
                        i - 1
                    ],
                )['times'][0]
            )
            cum_cm[i] = cum_cm[i - 1] + conditional_means['mean'][i]

    # n_x = len(x) if x else 0
    # n_x = len(x) if not x.empty else 0
    if len(x) > 0:
        n_x = len(x)
    else:
        n_x = 0

    bs_nrow = 0
    mean_cum_bs = None
    sql = None
    squ = None

    if n_x > 0:
        cum_x = np.zeros(n_x)
        cum_x[0] = x[0]
        for i in range(1, n_x):
            cum_x[i] = cum_x[i - 1] + x[i]

    bs_ncol = 0
    cum_bs = None
    events_in_the_future_tense = bootstrap_sample['events_in_the_future_tense']
    bootstrap_sample = bootstrap_sample['sample_matrix']
    if bootstrap_sample is not None and len(bootstrap_sample) > 0:
        bs_nrow = bootstrap_sample.shape[0]
        bs_ncol = bootstrap_sample.shape[1]
        cum_bs = np.zeros((bs_nrow, bs_ncol))
        for i in range(bs_nrow):
            cum_bs[i] = np.cumsum(bootstrap_sample[i])
        mean_cum_bs = np.mean(cum_bs, axis=0)
        squ = np.percentile(cum_bs, quantiles[0] * 100, axis=0)
        sql = np.percentile(cum_bs, quantiles[1] * 100, axis=0)

        real_serie = accumulate_values(x)

        if conditional_forecast is not None:
            # Coherent fan chart: over the observed history the table keeps
            # the unconditioned bootstrap envelope, but every future row
            # (quantile bounds, Mean and the median path) comes from the
            # conditional predictive distribution -- the same forward
            # simulation that anchors the point forecast. The legacy
            # quantile search over in-sample RMSE is dropped in favor of
            # the median path.
            n = len(x)
            m = len(conditional_forecast['mean'])
            sql[n:] = conditional_forecast['lower']
            squ[n:] = conditional_forecast['upper']
            mean_cum_bs[n:] = conditional_forecast['mean']
            nql = np.median(cum_bs, axis=0)
            nql[n:] = conditional_forecast['median']
            best_quantile = 0.5
        else:
            best_quantile = None
            min_mse = float('inf')

            # Iterar sobre cada quantil e calcular o MSE

            for quantile in quantiles:
                tmp = list(np.percentile(cum_bs, quantile * 100, axis=0))
                mse = _root_mean_squared_error(real_serie, tmp[:len(x)])

                if mse < min_mse:
                    min_mse = mse
                    best_quantile = quantile

            nql  = np.percentile(cum_bs, best_quantile * 100, axis=0)
        
        
        # best_prediction: conditional expected trajectory (new technique)
        # or, as a legacy fallback, the average of the `top_n_series`
        # bootstrap paths that best tracked the observed series.
        if conditional_trajectory is not None:
            # Conditional expected trajectory, on the absolute observed
            # time scale: calibrated model fit over the in-sample part and
            # state-based (virtual-age-conditioned) forecast for the future
            # interventions. See `wgrp.model._pred` for the construction.
            list_best_prediction = list(conditional_trajectory)
            best_prediction_absolute = True
        else:
            # Initialize lists to store the best series and their respective MSEs
            best_series = []
            mse_series = []

            # For each series generated from the bootstrap sample
            for i in range(bootstrap_sample.shape[0]):
                rando_serie = accumulate_values(bootstrap_sample[i, :])

                # Calculate the MSE by comparing the generated series with the real series
                mse = _root_mean_squared_error(real_serie, rando_serie[:len(real_serie)])

                # Add the series and MSE to the best series list if there's still space
                if len(mse_series) < top_n_series:
                    mse_series.append(mse)
                    best_series.append(rando_serie)
                else:
                    # Check if the new MSE is smaller than the largest MSE in the list (worst of the best series)
                    max_mse_index = mse_series.index(max(mse_series))
                    if mse < mse_series[max_mse_index]:
                        # Replace the series with the largest MSE with the new series
                        mse_series[max_mse_index] = mse
                        best_series[max_mse_index] = rando_serie

            # Calculate the minimum length among all the best series to avoid index out of range issues
            min_length = min([len(serie) for serie in best_series])

            # Calculate the point-by-point average among the best series
            list_best_prediction = [sum(best_series[j][i] for j in range(top_n_series)) / top_n_series for i in range(min_length)]
            best_prediction_absolute = False

        


    res = {
        'quantiles': {'lower': lower_quantile, 'upper': upper_quantile},
        'eventsInTheFutureTense': events_in_the_future_tense,
        'cumTimes': cum_x.tolist() if cum_x is not None else None,
        'cumQuantile': cum_q.tolist() if cum_q is not None else None,
        'cumCondMeans': cum_cm.tolist() if cum_cm is not None else None,
        'cumBootstraps': cum_bs.tolist() if cum_bs is not None else None,
        'meanBootstraps': mean_cum_bs.tolist()
        if mean_cum_bs is not None
        else None,
        'sampleLowerBound': sql.tolist() if sql is not None else None,
        'sampleUpperBound': squ.tolist() if squ is not None else None,
        'sampleCentralBound': None,
        'lowerBound': ql.tolist() if ql is not None else None,
        'upperBound': qu.tolist() if qu is not None else None,
        'centralBound': qc.tolist() if qc is not None else None,
        'newQuantile': nql.tolist() if nql is not None else None,
        'inicialTime': real_serie[0],
        'best_prediction' : list_best_prediction,
        'best_prediction_absolute' : best_prediction_absolute,
        'best_quantile' : best_quantile
    }

    return res


def add_time_diffs(data, time_unit):
    if time_unit not in [
        'days',
        'seconds',
        'microseconds',
        'milliseconds',
        'minutes',
        'hours',
        'weeks',
    ]:
        raise ValueError(
            "Invalid time_unit. Expected 'days', 'seconds', 'microseconds', 'milliseconds', 'minutes', 'hours', or 'weeks'."
        )

    if time_unit == 'days':
        divider = timedelta(days=1)
    elif time_unit == 'seconds':
        divider = timedelta(seconds=1)
    elif time_unit == 'microseconds':
        divider = timedelta(microseconds=1)
    elif time_unit == 'milliseconds':
        divider = timedelta(milliseconds=1)
    elif time_unit == 'minutes':
        divider = timedelta(minutes=1)
    elif time_unit == 'hours':
        divider = timedelta(hours=1)
    elif time_unit == 'weeks':
        divider = timedelta(weeks=1)
    # Parse dates
    dates = pd.to_datetime(data['date'], format='%Y-%m-%d %H:%M:%S')
    data_sorted = data.sort_values(by='date')
    dates_sorted = dates.sort_values()

    # Calculate time differences in hours (decimal)
    n_dates = len(dates_sorted)
    TBEs = dates_sorted.diff() / divider   # Convert timedelta to hours (float)
    TBEs.iloc[0] = pd.NA

    # Add TBEs to data
    data_sorted['TBE'] = TBEs
    data_sorted

    return data_sorted.dropna()


def _compute_forecasting_table(
    forecasting, initial_time=10, failure_times=None
):
    initial_time = forecasting['inicialTime']
    n = len(forecasting['cumTimes'])
    m = len(forecasting['meanBootstraps']) - n

    # Column names follow the quantiles used in the forecast: e.g.
    # 'Quantile_2.5'/'Quantile_97.5' for the default 95% interval, or
    # 'Quantile_5'/'Quantile_95' for a 90% one.
    quantiles = forecasting.get('quantiles') or {
        'lower': 0.025,
        'upper': 0.975,
    }
    lower_name = f"Quantile_{quantiles['lower'] * 100:g}"
    upper_name = f"Quantile_{quantiles['upper'] * 100:g}"

    intervention = list(range(1, n + m + 1))

    # The legacy simulated columns are in the bootstrap scale and take the
    # `initial_time` offset. When the future rows come from the conditional
    # predictive distribution (same scale as `best_prediction`), they are
    # already absolute and must not be shifted: the offset applies only to
    # the in-sample rows.
    if forecasting.get('best_prediction_absolute'):
        offsets = [initial_time] * n + [0.0] * m
    else:
        offsets = [initial_time] * (n + m)

    lower = [
        round(value + offset, 2)
        for value, offset in zip(forecasting['sampleLowerBound'], offsets)
    ]

    sample_central_bound = forecasting.get('sampleCentralBound', [])
    if sample_central_bound is None:
        sample_central_bound = []

    pib = [round(value + initial_time, 2) for value in sample_central_bound]

    mean = [
        round(value + offset, 2)
        for value, offset in zip(forecasting['meanBootstraps'], offsets)
    ]
    upper = [
        round(value + offset, 2)
        for value, offset in zip(forecasting['sampleUpperBound'], offsets)
    ]
    new = [
        round(value + offset, 2)
        for value, offset in zip(forecasting['newQuantile'], offsets)
    ]
    # The conditional expected trajectory already lives on the absolute
    # observed time scale; the legacy best-series prediction does not (it is
    # in the simulated scale and takes the `initial_time` offset like the
    # other columns).
    bp_offset = 0 if forecasting.get('best_prediction_absolute') else initial_time
    list_best_prediction = [
        round(value + bp_offset, 2) for value in forecasting['best_prediction']
    ]

    ret = pd.DataFrame(
        {
            'Intervention': intervention,
            lower_name: lower,
            'Mean': mean,
            upper_name: upper ,
            'newQuantile': new,
            'best_prediction' : list_best_prediction
        }
    )

    # Unconditioned bootstrap envelope over the whole simulated range
    # (observed history + future interventions): the common/legacy scheme,
    # on the raw simulated cumulative scale -- the same scale of the gray
    # bootstrap paths drawn by `wgrp_model.plot`, which does not apply the
    # `initial_time` offset.
    cum_bs = forecasting.get('cumBootstraps')
    if cum_bs is not None:
        cum_bs = np.asarray(cum_bs)
        unconditioned = {
            'lower': np.percentile(
                cum_bs, quantiles['lower'] * 100, axis=0
            ).tolist(),
            'mean': cum_bs.mean(axis=0).tolist(),
            'upper': np.percentile(
                cum_bs, quantiles['upper'] * 100, axis=0
            ).tolist(),
        }
    else:
        unconditioned = None

    return {
        'dataframe': ret,
        'n_forecasts_events': forecasting['eventsInTheFutureTense'],
        'best_quantile': forecasting['best_quantile'],
        'quantile_names': {'lower': lower_name, 'upper': upper_name},
        'unconditioned': unconditioned,
    }


def _summarize_ics_and_parameters_table(mle_objs, x, nDecs=2):

    df = pd.DataFrame()

    m = len(mle_objs)
    for i in range(m):
        mle_i = mle_objs[i]
        NM_i = mle_i['parameters']['formalism']
        IC_i = ic_wgrp(mle_i, x)

        row_i = {
            'Formalism': NM_i,
            'AIC': IC_i['AIC'],
            'AICc': IC_i['AICc'],
            'BIC': IC_i['BIC'],
            'LL': IC_i['LL'],
            'alpha': mle_i['a'],
            'beta': mle_i['b'],
            'q': mle_i['q'],
            'y_prev': None,
            'y_corr': None,
            
        }

        if NM_i == FORMALISM['KIJIMA_I']:
            row_i['y_prev'] = 1
            row_i['y_corr'] = 1
        elif NM_i == FORMALISM['KIJIMA_II']:
            row_i['y_prev'] = 0
            row_i['y_corr'] = 0
        elif NM_i == FORMALISM['INTERVENTION_TYPE']:
            thetas_i = mle_i.get('thetas') or {}
            row_i['y_prev'] = thetas_i.get(INTERVENTION_TYPE['PM'])
            row_i['y_corr'] = thetas_i.get(INTERVENTION_TYPE['CM'])
        df = pd.concat([df, pd.DataFrame([row_i])], ignore_index=True)

    bestIndex = df['BIC'].idxmin()
    df2 = df.copy()
    df2.iloc[:, 1:] = df2.iloc[:, 1:].round(nDecs)
    df3 = df2.loc[bestIndex].to_frame().T

    return {'df1': df2, 'df2': df3}
