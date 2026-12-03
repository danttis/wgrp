import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wgrp.compute import _cumulative_forecast_times, bootstrap_sample, add_time_diffs, _summarize_ics_and_parameters_table, _compute_forecasting_table, accumulate_values, _validate_quantiles, _simulate_forward_times, _isotonic_regression_fit
from wgrp.base_functions import Get, Parameters
from wgrp.getcomputer import _getMLE_objs
from wgrp.moments import _sample_conditional_moments, _conditional_moments
from wgrp.virtual_ages import _get_virtual_ages_and_a


def _fit(
    data,
    time_unit='days',
    cumulative=False,
    random_state=0,
    optimizer="ps",
    optimizer_options=None,
):
    if isinstance(data, pd.DataFrame):
        data = data.squeeze()  

    if pd.api.types.is_numeric_dtype(data) or all(isinstance(x, (int, float)) for x in data):
        type = 'numeric'
    else:
        try:
            #data = pd.to_datetime(data)
            type = 'date'
        except (ValueError, TypeError):
            raise ValueError("Invalid type. Expected 'date' or 'numeric'.")
    
    np.random.seed(random_state)

    if type == 'date':
        newData_i = add_time_diffs(
            data, time_unit=time_unit
        )
        TBEs = newData_i['TBE']
        event_types = list(newData_i['event_type'])
        
    elif type == 'numeric':
        if cumulative:
            cumulative_time = [
                data[i + 1] - data[i] for i in range(len(data) - 1)
            ]
            TBEs = cumulative_time
        else:
            TBEs = data
        event_types = ['Corrective'] * len(TBEs)
      
    mle_objs = _getMLE_objs(
        timesBetweenInterventions=list(TBEs),
        interventionsTypes=event_types,
        b=1,
        random_state = random_state,
        optimizer=optimizer,
        optimizer_options=optimizer_options,
    )

    return mle_objs, TBEs

PROPAGATION = Parameters().PROPAGATION
get_parameters = Get().get_parameters
get_optim = Get().get_optimum


def _pred(
    n_forecasts,
    mle_objs,
    TBEs,
    n_steps_ahead=0,
    random_series=10000,
    top_n_series=3,
    quantiles=(0.025, 0.975),
    random_state=0,
):
    if random_state is not None:
        # Reproducibility is the user's decision: seed the (NumPy-based)
        # sampling once here, so the bootstrap draws are reproducible
        # whenever the same `random_state` is informed.
        np.random.seed(random_state)

    df = _summarize_ics_and_parameters_table(mle_objs, TBEs)[
        'df1'
    ]

    # probabilityOfFailure = 5   # revisar
    # globals()['quantile']
    n = len(TBEs)

    optimum = get_optim(mle_objs, df)
    # print(optimum)
    print(f"alpha = {optimum['a']}")
    print(f"beta = {optimum['b']}")
    print(f"q = {optimum['q']}")
    if optimum.get('thetas'):
        print(f"thetas = {optimum['thetas']}")
    # Verifica se propagations é nulo (RP ou NHPP).
    if optimum['propagations'] is None:
        optimum['propagations'] = np.ones(n)
    # The online/streaming model objects do not carry the virtual ages:
    # recompute them from the fitted parameters when needed.
    if optimum.get('virtualAges') is None:
        optimum['virtualAges'] = _get_virtual_ages_and_a(
            optimum['b'], optimum['q'], optimum['propagations'], TBEs
        )['virtualAges']

    cF = np.sum(TBEs)
    m = n_forecasts

    # ---- best_prediction: conditional expected trajectory ----
    # In-sample part: theoretical conditional means E(X_i | v_{i-1}) (Eq. 5
    # of Ferreira et al., 2015) chained on the virtual ages fitted over the
    # observed history, calibrated against the observed cumulative times
    # via isotonic regression (least-squares monotone fit, PAVA).
    a_opt, b_opt, q_opt = optimum['a'], optimum['b'], optimum['q']
    expected_ins = np.zeros(n)
    v_prev = 0
    for i in range(n):
        expected_ins[i] = _conditional_moments(
            {'a': a_opt, 'b': b_opt}, v_prev
        )['mean']
        v_prev = optimum['virtualAges'][i]
    fitted_cumulative = np.cumsum(expected_ins)
    observed_cumulative = np.cumsum(TBEs)
    calibrated_fit = _isotonic_regression_fit(
        fitted_cumulative, observed_cumulative
    )
    # Terminal level bias of the model expectations over the observed
    # history: applied as a drift correction to the future path.
    drift = calibrated_fit[-1] - fitted_cumulative[-1]

    # Future part: expected interarrival times conditioned on the virtual
    # age left by the last observed intervention (Eq. 5 chained), anchored
    # at the last observed cumulative time. The types of the future
    # interventions are unknown, so their mixed Kijima coefficient is the
    # average of the ones fitted on the observed interventions.
    future_propagations = np.repeat(np.mean(optimum['propagations']), m)
    future_parameters = get_parameters(
        nSamples=random_series,
        nInterventions=m,
        a=a_opt,
        b=b_opt,
        q=q_opt,
        propagations=future_propagations,
        previousVirtualAge=optimum['virtualAges'][-1],
    )
    future_means = _sample_conditional_moments(future_parameters)['mean']
    future_cumulative = observed_cumulative[-1] + np.cumsum(future_means)

    conditional_trajectory = np.concatenate(
        (calibrated_fit, future_cumulative + drift)
    )

    # Conditional predictive distribution of the future interventions: the
    # same forward simulation that anchors the point forecast also drives
    # the prediction interval, the Mean column and the Median path
    # (newQuantile) of the forecast table, so that every future row of the
    # table comes from one single coherent distribution. (The legacy
    # bootstrap is unconditioned: its quantiles for the future
    # interventions can even fall before the current system time.)
    lower_q, upper_q = _validate_quantiles(quantiles)
    future_tbes = _simulate_forward_times(
        a_opt,
        b_opt,
        q_opt,
        future_propagations,
        optimum['virtualAges'][-1],
        m,
        random_series,
        random_state=None,  # already seeded above when random_state is set
    )
    future_cum_sim = observed_cumulative[-1] + np.cumsum(future_tbes, axis=1)
    # The isotonic drift is a location correction of the predictive
    # distribution: it shifts the whole future fan (bounds, mean and
    # median), not only the point forecast, so that `best_prediction`
    # always sits inside its own prediction interval.
    conditional_forecast = {
        'lower': np.percentile(future_cum_sim, lower_q * 100, axis=0) + drift,
        'mean': future_cum_sim.mean(axis=0) + drift,
        'median': np.median(future_cum_sim, axis=0) + drift,
        'upper': np.percentile(future_cum_sim, upper_q * 100, axis=0) + drift,
    }

    # The support of the next intervention time starts at the current
    # system time: the calibrated lower bound cannot fall into the past.
    conditional_forecast['lower'] = np.maximum(
        conditional_forecast['lower'], observed_cumulative[-1]
    )

    # For the out-of-sample events the intervention type is unknown, so the
    # mixed Kijima propagation is kept at the average of the coefficients
    # fitted on the observed events: for Kijima I and II this is exactly
    # their constant coefficient (1 and 0), and for the intervention
    # type-based formalism it is the average theta across the observed
    # interventions.
    pmPropagations = np.concatenate(
        (
            optimum['propagations'],
            np.repeat(np.mean(optimum['propagations']), m),
        )
    )
    parameters = get_parameters(
        nSamples=random_series,
        nInterventions=(n + m),
        a=optimum['a'],
        b=optimum['b'],
        q=optimum['q'],
        propagations=pmPropagations,
        cumulativeFailureCount=cF,
        timesPredictFailures=n_steps_ahead,
        nIntervetionsReal=n,
    )
   
    bSample = bootstrap_sample(parameters)
    theoreticalMoments = _sample_conditional_moments(parameters)

    forecasting = _cumulative_forecast_times(
        x=TBEs,
        bootstrap_sample=bSample,
        conditional_means=theoreticalMoments,
        parameters=parameters,
        probability_of_failure=n_forecasts,
        top_n_series=top_n_series,
        quantiles=quantiles,
        conditional_trajectory=conditional_trajectory,
        conditional_forecast=conditional_forecast,
    )

    forecasting_final = _compute_forecasting_table(forecasting, initial_time=10)
    forecasting_final['best_prediction_drift'] = drift

    return forecasting_final, optimum, df, parameters


def _conditional_pred(
    n_forecasts,
    mle_objs,
    TBEs,
    random_series=10000,
    quantiles=(0.025, 0.975),
    random_state=0,
):
    """
    Conditional (state-based) forecast of the next `n_forecasts` interventions.

    Instead of re-simulating the whole history and cherry-picking the
    bootstrap paths that best track the observed series (the `best_prediction`
    scheme), this is the standard GRP forecasting scheme (Yanez et al., 2002;
    Ferreira et al., 2015): the simulation starts from the virtual age left
    by the last observed intervention -- `optimum['virtualAges'][-1]` -- and
    only the future interarrival times are sampled, via the WGRP inverse
    transform (Eq. 12 of Ferreira et al., 2015).

    The point forecast is available in three flavors, all conditioned on the
    observed state: the mean and the median of the simulated paths, and the
    theoretical conditional mean E(X | a, b, v) (Eq. 5 of Ferreira et al.,
    2015) chained on the expected interarrival times.

    Returns:
        dict: A dictionary containing:
            - 'dataframe': Forecasts indexed from the (n+1)-th intervention
              on, with the quantile bounds, the simulated mean and median,
              and the theoretical conditional mean ('CondMean').
            - 'optimum': The selected WGRP model (same as `predict`).
            - 'parameters': The parameters used in the forward simulation.
            - 'previousVirtualAge': The conditioning virtual age.
            - 'quantile_names': Names of the quantile columns.
    """
    lower_q, upper_q = _validate_quantiles(quantiles)
    df = _summarize_ics_and_parameters_table(mle_objs, TBEs)['df1']
    optimum = get_optim(mle_objs, df)

    n = len(TBEs)
    m = n_forecasts

    if optimum['propagations'] is None:
        optimum['propagations'] = np.ones(n)

    # State left by the last observed intervention: every future event is
    # conditioned on this virtual age.
    previous_virtual_age = optimum['virtualAges'][-1]

    # The types of the future interventions are unknown, so their mixed
    # Kijima coefficient is the average of the ones fitted on the observed
    # interventions (for Kijima I and II this is their exact constant).
    future_propagations = np.repeat(np.mean(optimum['propagations']), m)

    tbes = _simulate_forward_times(
        a=optimum['a'],
        b=optimum['b'],
        q=optimum['q'],
        propagations=future_propagations,
        previous_virtual_age=previous_virtual_age,
        n_forecasts=m,
        n_samples=random_series,
        random_state=random_state,
    )

    # Cumulative intervention times, all starting from the last observed one
    cum_times = np.sum(TBEs) + np.cumsum(tbes, axis=1)
    mean = cum_times.mean(axis=0)
    median = np.median(cum_times, axis=0)
    lower = np.percentile(cum_times, lower_q * 100, axis=0)
    upper = np.percentile(cum_times, upper_q * 100, axis=0)

    # Theoretical conditional means (Eq. 5 of Ferreira et al., 2015),
    # chained on the expected interarrival times.
    parameters = get_parameters(
        nSamples=random_series,
        nInterventions=m,
        a=optimum['a'],
        b=optimum['b'],
        q=optimum['q'],
        propagations=future_propagations,
        previousVirtualAge=previous_virtual_age,
    )
    cond_means = _sample_conditional_moments(parameters)
    theoretical = np.sum(TBEs) + np.cumsum(cond_means['mean'])

    lower_name = f"Quantile_{lower_q * 100:g}"
    upper_name = f"Quantile_{upper_q * 100:g}"

    dataframe = pd.DataFrame(
        {
            'Intervention': list(range(n + 1, n + m + 1)),
            lower_name: np.round(lower, 2),
            'Mean': np.round(mean, 2),
            'Median': np.round(median, 2),
            upper_name: np.round(upper, 2),
            'CondMean': np.round(theoretical, 2),
        }
    )

    return {
        'dataframe': dataframe,
        'optimum': optimum,
        'parameters': parameters,
        'previousVirtualAge': previous_virtual_age,
        'quantile_names': {'lower': lower_name, 'upper': upper_name},
    }


class wgrp_model:
    """The `wgrp_model` class is the main function of the package and it controls all other functions.
    Although all other functions can be used separately, this class provides two main functions:

    - `fit`: Works similarly to many machine learning packages, fitting WGRP models to the times between 
    events (TBEs) data and returning a DataFrame with the parameters of a 
    number of WGRP formalisms (i.e. Renew Processes - RP, Non-Homogeneous Poisson Processes - NHPP, Kijima I, 
    Kijima II, and Intervention type-based models). Further, a list with the TBEs is returned.
    - `predict`: Also works similarly to machine learning packages, receiving the number of events for
    which the times until occurrence must be forecasted (i.e. out-of-sample predictions) and returning a
    DataFrame with the index of each event, the quantiles of the prediction interval (2.5% and 97.5% by
    default, configurable via the `quantiles` argument), and the mean value of the times to occur the
    events under study.

    - Objects:
        The class provides some objects used in modeling that are also directly accessible:
            - `TBEs_`: contains the values ​​collected from the times between events (TBEs).
            - `optimum_`: stores the parameters of the best selected formalism, generally used for the options in the `predict` function.
            - `mle_objs_`: similar to `optimum_`, but includes the parameters of all formalisms used (RP, Non-Homogeneous Poisson Processes - NHPP, Kijima I, Kijima II and models based on intervention types).
            - `df_`: a DataFrame that presents the series data, the best modeling for the configurations, and the performance measures of each formalism, such as AIC, AICc, BIC and Log-Likelihood (LL).
    """

    def __init__(self):
        self.TBEs_ = None    # Attributes to store the fitting results
        self.name = None
        self.mle_objs_ = None
        self.optimum_ = None
        self.df_ = None
        self.predictions = None
        self.conditional_predictions = None
        self.time_unit = None
        self.parameters = None
        self.n_steps_ahead = None

    def fit(
        self,
        data,
        time_unit='days',
        cumulative=False,
        random_state=0,
        optimizer="ps",
        optimizer_options=None,
    ):
        """
        Fits WGRP models to the provided data. Although the function does not return anything explicitly, 
        it computes the `mle_objs_` attribute, a list of Maximum Likelihood Estimation (MLE) objects, and 
        `TBEs_`, a list of times between events (TBEs).

        Parameters:
            data (pd.DataFrame or list):
                Data to be fitted by the model.One can use a DataFrame with columns named `date` and
                `event_type` (assuming values like `Preventive` or `Corrective`, for instance). The
                `event_type` column drives the intervention type-based (mixed Kijima) formalism, in which
                one propagation coefficient is estimated per intervention type present in the data. One can
                also use a list with the TBEs (`numeric` values); in this case, the nature of the interventions is not
                taken into account.
            time_unit (str):
                Time unit for analyzing intervals between interventions. It can be 'weeks', 'days', 'hours', 
                'minutes', 'seconds', 'microseconds', 'milliseconds'. Default is 'days'.
            cumulative (bool):
                Indicates if the provided numeric times are cumulative. Default is `False`. there are two 
                options for `data": TBEs if `cumulative = False` (e.g. [2, 4, 3, 5]), or  
                `cumulative = True` (e.g. [2, 6, 9, 14]). 
            optimizer (str): 
                Selects the type of optimizer to use, either "ps" for particle swarm (default) or "sa" for simulated annealing.
            optimizer_options (dict, optional):
                Additional parameters passed to the selected optimizer. Particle
                swarm options are passed to `pyswarm.pso`; simulated annealing
                options are passed to `scipy.optimize.dual_annealing`.



        Examples:
            >>> TBEs = [0.2, 1, 5, 7, 89, 21, 12]
            >>> model = wgrp_model()
            >>> model.fit(TBEs, time_unit='minutes')
        """
        # Calls the fit_f method of Fit_grp to fit the model
        self.time_unit = time_unit
        self.mle_objs_, self.TBEs_ = _fit(
            data,
            time_unit,
            cumulative,
            random_state,
            optimizer,
            optimizer_options,
        )

    def predict(
        self,
        n_forecasts=1,
        n_steps_ahead=0,
        random_series=10000,
        top_n_series=3,
        quantiles=(0.025, 0.975),
        random_state=0,
    ):
            """
            Makes future (out-of-sample) forecasts based on the desired number of steps ahead.

            Attributes:
                self.optimum_: Stores the optimum value calculated during the prediction process. It is
                updated with each call of the predict function.
                self.df_: Stores the DataFrame used in the prediction calculations. It is updated with new
                predictions each time the predict function is called.

            Parameters:
                n_forecasts (int): Number of future events to be calculated.
                n_steps_ahead (int, optional): Number of events to be considered in the future.
                Default is 0.
                random_series (int, optional): Specifies the number of random series to be generated for the
                prediction process. The default is 10,000. This method generates random series and averages
                them to return a more robust prediction. Increasing this number may lead to slower performance
                but potentially more accurate results.
                top_n_series (int, optional): Deprecated: kept for backward
                compatibility, no longer used. The `best_prediction` used to be
                the average of the `top_n_series` bootstrap paths that best
                tracked the observed series (a selection that cherry-picks
                in-sample noise and is dominated by state-based forecasting).
                quantiles (tuple of 2 float, optional): The lower and upper quantiles of the prediction
                interval, in any order. The default is `(0.025, 0.975)`, i.e. a 95% interval, whose
                bounds appear in `self.df_` as the `Quantile_2.5` and `Quantile_97.5` columns. Any other
                pair of distinct probabilities in (0, 1) can be used instead -- e.g.
                `quantiles=(0.05, 0.95)` for a 90% interval, reported as `Quantile_5` and
                `Quantile_95`.
                random_state (int or None, optional): Seed of the random generator that drives the
                bootstrap sampling. The default is 0, making the predictions reproducible: the same
                fitted model, arguments, and `random_state` always lead to the same forecasts. Pass
                `random_state=None` to let the sampling vary from call to call.

            Returns:
                Array: Returns the n-step-ahead conditional forecast of the
                cumulative intervention times (`best_prediction` column of
                `self.df_`, from the (n+1)-th intervention on).

            Notes:
                The `best_prediction` is a conditional expected trajectory:
                over the observed history it is the theoretical conditional
                mean E(X | a, b, v) (Eq. 5 of Ferreira et al., 2015) chained
                on the fitted virtual ages, calibrated against the observed
                cumulative times via isotonic regression; for the future
                interventions it is the expected interarrival time conditioned
                on the virtual age left by the last observed intervention,
                anchored at the last observed cumulative time (plus the
                calibrated terminal drift). See also `predict_conditional`.

            References:
                - Ferreira RJ, Firmino PRA, Cristino CT (2015):
                A Mixed Kijima Model Using the Weibull-Based Generalized Renewal Processes.
                PLoS ONE, 10(7), e0133772. https://doi.org/10.1371/journal.pone.0133772
                (theoretical conditional mean, Eq. 5; inverse transform sampling, Eq. 12)
                - Yanez M, Joglar F, Modarres M (2002):
                Generalized renewal process for analysis of repairable systems with limited
                failure experience. Reliability Engineering & System Safety, 77(2), 167-180.
                https://doi.org/10.1016/S0951-8320(02)00044-3
                (state-based GRP forecasting conditioned on the virtual age)
                - Barlow RE, Bartholomew DJ, Bremner JM, Brunk HD (1972):
                Statistical Inference under Order Restrictions. Wiley, New York.
                (isotonic regression via pool-adjacent-violators, used in the calibration)

            Examples:
                >>> TBEs = [0.2, 1, 5, 7, 89, 21, 12]
                >>> model = wgrp_model()
                >>> model.fit(TBEs, time_unit='minutes')
                >>> predictions = model.predict(3)
                alpha = 1.1910588150112185
                beta = 0.4112312204674815
                q = 1
            """

            # Fail fast on invalid quantiles, before any heavy computation.
            _validate_quantiles(quantiles)
            self.predictions, self.optimum_, self.df_, self.parameters = _pred(
                n_forecasts, list(self.mle_objs_), list(self.TBEs_), n_steps_ahead,
                random_series, top_n_series, quantiles, random_state
            )
            return self.predictions['dataframe']['best_prediction'].iloc[len(self.TBEs_)-1:].values

    def predict_conditional(
        self,
        n_forecasts=1,
        random_series=10000,
        quantiles=(0.025, 0.975),
        random_state=0,
    ):
        """
        Conditional (state-based) forecast of the next interventions.

        Unlike `predict` -- whose `best_prediction` re-simulates the whole
        history from scratch and averages the bootstrap paths that best
        tracked the observed series -- this method conditions the forecast on
        the current state of the system: the virtual age left by the last
        observed intervention, as estimated by the fitted model. Only the
        future interarrival times are sampled, via the WGRP inverse transform
        (Eq. 12 of Ferreira et al., 2015). This is the standard GRP
        forecasting scheme of the literature (Yanez et al., 2002; Ferreira
        et al., 2015).

        References:
            - Yanez M, Joglar F, Modarres M (2002):
            Generalized renewal process for analysis of repairable systems with limited
            failure experience. Reliability Engineering & System Safety, 77(2), 167-180.
            https://doi.org/10.1016/S0951-8320(02)00044-3
            - Ferreira RJ, Firmino PRA, Cristino CT (2015):
            A Mixed Kijima Model Using the Weibull-Based Generalized Renewal Processes.
            PLoS ONE, 10(7), e0133772. https://doi.org/10.1371/journal.pone.0133772

        Attributes:
            self.conditional_predictions: Stores the full result of the
            prediction process. It is updated with each call of this function.

        Parameters:
            n_forecasts (int): Number of future events to be forecast.
            random_series (int, optional): Number of forward-simulated
            paths. The default is 10,000.
            quantiles (tuple of 2 float, optional): The lower and upper
            quantiles of the prediction interval, in any order. The default
            is `(0.025, 0.975)` (95% interval).
            random_state (int or None, optional): Seed of the random
            generator that drives the forward simulation. The default is 0
            (reproducible); pass `None` to let the sampling vary.

        Returns:
            DataFrame: Forecasts indexed from the (n+1)-th intervention on,
            with the quantile bounds (`Quantile_2.5`/`Quantile_97.5` by
            default), the simulated mean (`Mean`) and median (`Median`) of the
            cumulative intervention times, and the theoretical conditional
            mean (`CondMean`, Eq. 5 of Ferreira et al., 2015).

        Examples:
            >>> TBEs = [0.2, 1, 5, 7, 89, 21, 12]
            >>> model = wgrp_model()
            >>> model.fit(TBEs, time_unit='minutes')
            >>> predictions = model.predict_conditional(2)
        """

        # Fail fast on invalid quantiles, before any heavy computation.
        _validate_quantiles(quantiles)
        self.conditional_predictions = _conditional_pred(
            n_forecasts,
            list(self.mle_objs_),
            list(self.TBEs_),
            random_series,
            quantiles,
            random_state,
        )
        return self.conditional_predictions['dataframe']
    
    def plot(self, n_random_series=10, random_state=0):
        """
        Plots a comparison of real series, bootstrapped series, and predicted quantiles with optional random series.

        Parameters:
            n_random_series : int, optional
                The number of random series to be generated from the bootstrap samples. Default is 10.
            random_state : int or None, optional
                Seed of the random generator that drives the plotted bootstrap
                series. The default is 0, making the plot reproducible: the
                same fitted model and arguments always lead to the same gray
                series. Pass `random_state=None` to let them vary from call to
                call.

        Description:
            This function generates a plot that displays:
            - Randomly generated series based on bootstrapped samples: unconditioned paths over the observed history, and paths conditioned on the state left by the last observed intervention for the future events.
            - The observed real series.
            - The prediction interval (quantile bounds) and the mean of the WGRP predictions -- over the future events they come from the conditional predictive distribution.
            - The median path and the 'best prediction'.
            - The end of the training data marked with a vertical dashed green line.

        The plot visually compares the actual data with the predictions and quantiles, giving insights into how well
        the model fits the observed series.

        Returns:
            None: The function displays a matplotlib plot.
        """

        # Reproducibility of the plotted series is the user's decision.
        if random_state is not None:
            np.random.seed(random_state)

        # Set the number of samples for the bootstrap
        self.parameters['nSamples'] = n_random_series

        # Generate random series using bootstrap sampling
        random_series = bootstrap_sample(self.parameters)['sample_matrix']

        # Accumulate real series values
        real_serie = accumulate_values(self.TBEs_)

        best_quantile = self.predictions['best_quantile']

        # The quantile columns are named after the quantiles chosen in the
        # last `predict` call (e.g. 'Quantile_2.5'/'Quantile_97.5' for the
        # default 95% interval, 'Quantile_5'/'Quantile_95' for a 90% one).
        quantile_names = self.predictions.get(
            'quantile_names', {'lower': 'Quantile_2.5', 'upper': 'Quantile_97.5'}
        )

        # Create a figure and axis for plotting
        fig, ax = plt.subplots()

        n = len(self.TBEs_)
        m = random_series.shape[1] - n  # number of forecast interventions

        # In-sample gray paths: unconditioned bootstrap envelope over the
        # observed history
        for i in range(random_series.shape[0]):
            ax.plot(accumulate_values(random_series[i, :n]), label=None, color='gray', linewidth=0.5)

        # Future gray paths: forward simulation conditioned on the state
        # left by the last observed intervention -- the same distribution
        # that drives the prediction interval and the point forecast
        if m > 0 and self.optimum_ is not None:
            opt = self.optimum_
            if opt['propagations'] is None:
                opt['propagations'] = np.ones(n)
            future_props = np.repeat(np.mean(opt['propagations']), m)
            anchor = np.sum(self.TBEs_)
            forward_tbes = _simulate_forward_times(
                opt['a'],
                opt['b'],
                opt['q'],
                future_props,
                opt['virtualAges'][-1],
                m,
                n_random_series,
                random_state=None,  # already seeded above
            )
            for i in range(n_random_series):
                ax.plot(
                    range(n, n + m),
                    anchor + np.cumsum(forward_tbes[i]),
                    label=None,
                    color='gray',
                    linewidth=0.5,
                )

        # Plot the predicted upper quantile
        ax.plot(self.predictions['dataframe'][quantile_names['upper']], label='Theoretical Quantiles', color='black')

        # Plot the predicted mean of the WGRP model
        ax.plot(self.predictions['dataframe']['Mean'], label='WGRP Mean', color='red')

        # Plot the predicted lower quantile
        ax.plot(self.predictions['dataframe'][quantile_names['lower']], label=None, color='black')

        # Plot the 'best quantile' in orange
        ax.plot(self.predictions['dataframe']['newQuantile'], label=f'Best Quantile {best_quantile}', color='orange')

        # Plot the 'best prediction' in green
        ax.plot(self.predictions['dataframe']['best_prediction'], label='Best Prediction', color='green')

        # Plot the real observed series in blue
        ax.plot(real_serie, label='Observed Series', color='blue')

        # Mark the end of the training data with a vertical dashed line
        ax.axvline(x=len(real_serie) - 1, color='green', linestyle='--', label='End of Train Data')

        # Display the legend
        ax.legend()

        # Set axis labels
        ax.set_xlabel('Occurrences')
        ax.set_ylabel(f'Time in {self.time_unit}')

        # Show the plot
        plt.show()



