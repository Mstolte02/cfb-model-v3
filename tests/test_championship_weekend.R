library(jsonlite)
source('scripts/committee_timeline.R')
source('scripts/championship_weekend.R')
P4_CONFS <- c('SEC','ACC','Big 12','Big Ten')
G6_CONFS <- c('Mountain West')
names_fbs <- c(paste0('T',rep(1:5,each=2),c('A','B')),paste0('Idle',1:15))
conference <- c(rep(c(P4_CONFS,'Mountain West'),each=2),rep('SEC',15))
teams <- data.frame(team=c(names_fbs,paste0('FCS',1:25)),conference=c(conference,rep('FBS Independents',25)),postseason_eligible=c(rep(TRUE,25),rep(FALSE,25)))
poll <- list(games_through='2026-11-23',rankings=lapply(1:25,function(i) list(team=names_fbs[i],rank=i)))
regular <- data.frame(game_type='REG',week=1L,home_team=names_fbs,away_team=paste0('FCS',1:25),result=7,home_points=14,away_points=7,neutral=0L)
schedule <- lapply(1:25,function(i) list(d='2026-11-21',w=1L))
fixtures <- data.frame(conference=c(P4_CONFS,'Mountain West'),home_team=paste0('T',1:5,'A'),away_team=paste0('T',1:5,'B'),neutral=1L,result=NA_real_)
fitted <- fromJSON('viz/data/committee_timeline_model.json',simplifyVector=FALSE)
called <- 0L
fixed_results <- function(teams,games,week,spec) {
  stopifnot(all(games$game_type=='CONF_CHAMP'),nrow(games)==10L)
  called <<- called+1L
  games$result <- rep(c(14,-21,7,-10,3),2)
  list(games=games)
}
before <- regular
d <- weekend_draws(regular,teams,poll,fitted,fixtures,NULL,fixed_results,2L)
stopifnot(called==1L,identical(regular,before),ncol(d$rank)==2L,
          all(d$rank[,1]==d$rank[,2]),sum(!is.na(d$seed[,1]))==12L,
          all(d$wins[11:25,1]==1),all(d$losses[11:25,1]==0))
# Compare the optimized title-only calculation with the original weekly model.
titles <- data.frame(sim=1L,game_type='CONF_CHAMP',week=2L,home_team=fixtures$home_team,away_team=fixtures$away_team,result=c(14,-21,7,-10,3),home_points=NA_real_,away_points=NA_real_,neutral=1L)
regular$sim <- 1L
combined <- rbind(regular[,names(titles)],titles)
reference <- committee_timeline_scores(data.frame(sim=1L,team=names_fbs),combined,poll,fitted,names_fbs,setNames(teams$conference,teams$team))
stopifnot(identical(as.integer(d$rank[,1]),as.integer(31-reference$score)))
set.seed(42)
for(i in 1:100){
  scores <- setNames(sample(1:10,25,replace=TRUE),names_fbs)
  h2h <- matrix(runif(625)<.1,25,25,dimnames=list(names_fbs,names_fbs));diag(h2h)<-FALSE
  edges <- which(h2h,arr.ind=TRUE)
  wins <- paste(names_fbs[edges[,1]],names_fbs[edges[,2]],sep='\r')
  stopifnot(identical(weekend_pod_order(scores,h2h,.25),committee_pod_order(scores,wins,.25)))
}
# Regular-season missing results are rejected rather than simulated.
regular$result[1] <- NA_real_
stopifnot(inherits(try(weekend_draws(regular,teams,poll,fitted,fixtures,NULL,fixed_results,2),silent=TRUE),'try-error'))
cat('Championship-only draws: locked participants and regular records, no REG outcomes, weekly model parity, pod parity, 12-team selection passed\n')

# The displayed bracket is one deterministic scoreline scenario, not marginal averages.
for(e in parse('scripts/simulate_playoff.R')) {
  if(is.call(e)&&identical(e[[1]],as.name('<-'))&&is.symbol(e[[2]])&&
     as.character(e[[2]]) %in% c('row_number','build_bracket')) eval(e)
}
`%||%` <- function(x,y) if(is.null(x)) y else x
probability <- function(home,away,neutral,spec) rep(.82,length(home))
football <- list(margin=list(sigma=17.0736033627),points=list(intercept=23,coef=c(0,0,0)),
  teams=setNames(lapply(names_fbs,function(t) c(0,0)),names_fbs))
scorelines <- weekend_scorelines(fixtures,list(),football)
stopifnot(all(scorelines$home_points==31),all(scorelines$away_points==15),all(scorelines$result==16))
regular$result[1] <- 7
probability_rows <- lapply(seq_along(names_fbs),function(i) list(team=names_fbs[i],
  conference=conference[i],predicted_resume_score=26-i,conf_champ=if(grepl('B$',names_fbs[i])) 1 else 0,
  seeds=as.list(rep(1/12,12))))
before_rows <- probability_rows
set.seed(42);before_rng <- .Random.seed
bracket <- weekend_point_projection(regular,teams,poll,fitted,fixtures,list(),football,probability_rows)
stopifnot(identical(before_rng,.Random.seed),identical(before_rows,probability_rows),
          length(bracket$seeds)==12L,length(bracket$committee_rankings)==25L,
          identical(bracket$projection_type,'predicted-scorelines'),
          all(paste0('T',1:4,'A') %in% unlist(bracket$auto_bids)),
          !any(paste0('T',1:4,'B') %in% unlist(bracket$auto_bids)))
cat('Deterministic scoreline bracket: 31-15 alignment, coherent ranks, exact champions, unchanged probability rows and RNG passed\n')
