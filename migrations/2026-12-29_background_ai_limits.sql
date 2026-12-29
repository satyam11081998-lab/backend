-- Per-IST-day reservations count attempted calls, including rejected drafts
-- and network failures. No user information or request text is stored.
create table public.mece_background_ai_budget (
    ist_date date not null,
    feature text not null,
    calls integer not null check (calls > 0),
    reserved_microusd integer not null check (reserved_microusd >= 0),
    primary key (ist_date, feature)
);
alter table public.mece_background_ai_budget enable row level security;
revoke all on public.mece_background_ai_budget from public, anon, authenticated;
grant select, insert, update on public.mece_background_ai_budget to service_role;

create function public.mece_reserve_background_ai(p_feature text, p_microusd integer)
returns boolean language plpgsql security invoker set search_path = ''
as $$
declare
    daily_limit integer;
    call_limit integer;
begin
    -- One microdollar is $0.000001. Four independent envelopes total $0.25.
    -- A separate single-use latch bounds scheduled blog runs if ever resumed.
    case p_feature
        when 'daily_content' then daily_limit := 100000; call_limit := 6;
        when 'news_classify' then daily_limit := 100000; call_limit := 18;
        when 'seo_writer' then daily_limit := 40000; call_limit := 4;
        when 'seo_critique' then daily_limit := 10000; call_limit := 3;
        when 'scheduled_blog' then daily_limit := 0; call_limit := 1;
        else return false;
    end case;
    if p_microusd is null or p_microusd > daily_limit
       or p_microusd < (case when p_feature='scheduled_blog' then 0 else 1 end)
    then return false; end if;
    insert into public.mece_background_ai_budget as b
        (ist_date, feature, calls, reserved_microusd)
    values ((statement_timestamp() at time zone 'Asia/Kolkata')::date, p_feature, 1, p_microusd)
    on conflict (ist_date, feature) do update
        set calls=b.calls+1, reserved_microusd=b.reserved_microusd+excluded.reserved_microusd
        where b.calls < call_limit and b.reserved_microusd <= daily_limit - excluded.reserved_microusd;
    return found;
end;
$$;
revoke all on function public.mece_reserve_background_ai(text,integer) from public, anon, authenticated;
grant execute on function public.mece_reserve_background_ai(text,integer) to service_role;
