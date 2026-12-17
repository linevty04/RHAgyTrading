"""Persistent optional GPU simulator for calibrated research inputs only."""
import math


class SimulationWorker:
    def __init__(self, memory_fraction=0.60):
        import torch
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cuda':
            torch.cuda.set_per_process_memory_fraction(memory_fraction)
        torch.set_num_threads(2)

    def terminal_payoffs(self, *, spot, strike, years, annual_drift, annual_volatility,
                         premium, option_type, calibration, standard_error_target=0.005,
                         max_paths=1000000):
        if calibration.get('source') != 'observed' or not calibration.get('version'):
            raise ValueError('Versioned observed-data calibration required')
        if option_type not in ('call','put') or min(spot,strike,years,annual_volatility) <= 0:
            raise ValueError('Invalid option inputs')
        if not all(math.isfinite(x) for x in (spot,strike,years,annual_drift,annual_volatility,premium)):
            raise ValueError('Finite inputs required')
        torch=self.torch
        count=0;total=0.;squares=0.;wins=0
        with torch.inference_mode():
            while count < max_paths:
                n=min(50000,max_paths-count)
                z=torch.randn(n,device=self.device,dtype=torch.float64)
                terminal=spot*torch.exp((annual_drift-.5*annual_volatility**2)*years+
                                       annual_volatility*math.sqrt(years)*z)
                payoff=torch.clamp(terminal-strike if option_type=='call' else strike-terminal,min=0)-premium
                total+=float(payoff.sum().item());squares+=float((payoff**2).sum().item())
                wins+=int((payoff>0).sum().item());count+=n
                variance=max(0.,(squares-total**2/count)/max(1,count-1))
                se=math.sqrt(variance/count)
                if se <= standard_error_target:break
        return {'expected_payoff_per_share':total/count,'probability_terminal_net_profit':wins/count,
                'monte_carlo_standard_error':se,'paths':count,'device':self.device,
                'calibration_version':calibration['version'],
                'limitations':'Terminal European payoff; excludes American exercise, execution costs and model uncertainty. Research only.'}
